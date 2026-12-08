"""Train and evaluate the raster GIF-TTE model and its modality ablations."""
from __future__ import annotations
import argparse, csv, inspect, json, math, random, sys, time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch

DEFAULTS = dict(
    d_model=256, layers=3, nhead=8, ffn_mult=4, max_len=192,
    seed=12, lr=0.001, weight_decay=0.01, batch_size=64, epochs=25,
    dropout=0.2, modality_dropout=0.1, grad_clip=5.0,
    patience=10, es_min_delta=0.5, warmup_epochs=1.0, ema=0.996,
    huber_delta=0.5, sec_weight=1.0, step_loss_weight=0.3,
    max_train_sec=7200, iqr_k=1.5, lazy_subgnn=True,
    deterministic=True, use_graph=True, use_map=True,
    subgnn={'trainable_cc': False, 'freeze_node_embeds': True},
)


def set_deterministic(on):
    import os
    if on:
        # cuBLAS читает переменную при создании handle: ставим до первой матричной операции.
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    # torch < 2.1 не умеет детерминированно scatter_add_/gather для 2D CUDA-тензоров (агрегация PyG
    # в SubGNN): строгий режим там падает. Для старого torch — warn_only: детерминированно всё, что
    # torch умеет, остальное с предупреждением. На torch >= 2.1 режим строгий, как раньше.
    old = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]) < (2, 1)
    torch.use_deterministic_algorithms(bool(on), warn_only=bool(on) and old)
    torch.backends.cudnn.deterministic = bool(on)
    torch.backends.cudnn.benchmark = False


class EMA:
    def __init__(self, model, decay):
        self.decay = float(decay)
        self.steps = 0
        self.params = {n: p for n, p in model.named_parameters()
                       if p.requires_grad and 'cc_embed' not in n}
        self.shadow = {n: p.detach().clone() for n, p in self.params.items()}

    @torch.no_grad()
    def update(self):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        for n, p in self.params.items():
            self.shadow[n].mul_(d).add_(p.detach(), alpha=1 - d)

    @torch.no_grad()
    def swap(self):
        for n, p in self.params.items():
            tmp = p.detach().clone()
            p.copy_(self.shadow[n])
            self.shadow[n].copy_(tmp)


def run_epoch(model, loader, device, split, cfg, optimizer=None, amp=False, scaler=None,
              ema=None, step_sched=None, collect=False, max_batches=0):
    from giftte_v3.data import to_device
    model.train(optimizer is not None)
    preds, labels, trip_ids = [], [], []
    loss_total = torch.zeros((), device=device); count = 0
    bad_streak = bad_total = 0
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        batch = to_device(batch, device)
        with torch.set_grad_enabled(optimizer is not None):
            ctx = torch.autocast('cuda', dtype=torch.float16) if amp else nullcontext()
            with ctx:
                o = model(batch, split=split)
                loss = model.compute_loss(batch, o)
            if optimizer is not None:
                if not torch.isfinite(loss):
                    # На torch 2.3 не срабатывало ни разу. Батч пропускаем и пишем диагноз;
                    # 20 подряд — веса уже испорчены, останавливаемся.
                    bad_streak += 1; bad_total += 1
                    if bad_total <= 5 or bad_streak >= 20:
                        bad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
                        sc = scaler.get_scale() if scaler is not None and scaler.is_enabled() else None
                        print(f'[nonfinite] batch {i}: loss={loss.item()} '
                              f'pred_finite={bool(torch.isfinite(o["pred_sec"]).all())} '
                              f'nonfinite_params={len(bad)} {bad[:3]} grad_scale={sc}', flush=True)
                    if bad_streak >= 20:
                        raise RuntimeError(f'non-finite loss in {bad_streak} batches in a row')
                    continue
                bad_streak = 0
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
                    scaler.step(optimizer); scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
                    optimizer.step()
                if step_sched is not None:
                    step_sched.step()
                if ema is not None:
                    ema.update()
        n = o['pred_sec'].numel()
        loss_total += loss.detach().float() * n; count += n
        preds.append(o['pred_sec'].detach().float())
        labels.append(batch['y_sec'].flatten().detach().float())
        if collect:
            trip_ids.extend(batch['trip_ids'])
    p = torch.cat(preds).cpu().numpy(); y = torch.cat(labels).cpu().numpy()
    err = np.abs(p - y)
    out = {'loss': float(loss_total.cpu()) / count, 'mae': float(err.mean()),
           'rmse': float(np.sqrt(np.square(p - y).mean())),
           'mape': float((err / np.maximum(np.abs(y), 1.0)).mean() * 100), 'n': int(count)}
    if collect:
        out['_rows'] = list(zip(trip_ids, y.tolist(), p.tolist()))
    return out


def make_subgnn(graph_dir, baseline, cfg, save_dir):
    from omegaconf import OmegaConf
    from src.giftte.subgnn_bridge import bind_subgnn
    conf = OmegaConf.create(dict(model=OmegaConf.load(str(baseline / 'conf/model/giftte.yaml')),
        seed=cfg['seed'], trainer=dict(batch_size=cfg['batch_size'], lr=cfg['lr'],
                                       grad_clip_norm=cfg['grad_clip'], save_dir=str(save_dir))))
    params = OmegaConf.to_container(conf.model.subgnn.hparams, resolve=True)
    params.update(cfg['subgnn'])
    sg_cls, sg_conf = bind_subgnn(project_root=str(graph_dir))
    p = conf.model.subgnn
    sg = sg_cls(hparams=params, graph_path=str(p.graph_path), subgraph_path=str(p.subgraph_path),
                embedding_path=str(p.embedding_path), similarities_path=str(p.similarities_path),
                shortest_paths_path=str(p.shortest_paths_path), degree_dict_path=str(p.degree_dict_path),
                ego_graph_path=str(p.ego_graph_path))
    from giftte_lab.memory import skip_unused_cc_tables
    if skip_unused_cc_tables(sg):
        print('[mem] trainable_cc=False: CC tables are not built (unused by encode_subgraph)', flush=True)
    if cfg['lazy_subgnn']:
        from giftte_lab.lazy_subgnn import make_lazy
        make_lazy(sg, cfg['seed'])
    sg.prepare_data()
    return sg, sg_conf


def detect_duplicated_road_length(prepared, trips, road_attr):
    schema_path = prepared.with_name('schema.json')
    if not schema_path.is_file():
        return None
    schema = json.loads(schema_path.read_text(encoding='utf-8'))
    step_names = schema.get('step_features', [])
    road_types = schema.get('road_types', [])
    if 'road_length_log' not in step_names or not road_types:
        return None
    step_col = step_names.index('road_length_log')
    # The OLD graph.npz places log1p(segment length) after the road-class one-hot.
    attr_col = len(road_types)
    if road_attr.shape[1] <= attr_col or trips.step_features.shape[1] <= step_col:
        return None
    for start in range(0, len(trips.road_seq), 1_000_000):
        points = slice(start, start + 1_000_000)
        if not np.allclose(trips.step_features[points, step_col],
                           road_attr[trips.road_seq[points], attr_col], rtol=0, atol=1e-6):
            return None
    return step_col, attr_col


def iqr_bounds(prepared, k):
    """Фильтр бейзлайнов: q25,q75 по Total_time всех поездок города;
    lower = min(0, q25 - k*IQR), upper = q75 + k*IQR."""
    t = np.load(prepared)['target_sec'].astype(np.float64)
    q25, q75 = np.percentile(t, [25.0, 75.0]); iqr = q75 - q25
    return min(0.0, q25 - k * iqr), q75 + k * iqr


def filter_targets(ds, lo, hi, name):
    trips = getattr(ds, 'trip_data', ds)
    y = np.asarray(trips.target_sec)
    keep = [i for i, m in enumerate(ds.matches) if lo <= y[m[1]] <= hi]
    dropped = len(ds.matches) - len(keep)
    ds.matches = [ds.matches[i] for i in keep]
    if hasattr(ds, 'sequence_lengths'):
        ds.sequence_lengths = [ds.sequence_lengths[i] for i in keep]
    print(f'[filter] {name}: kept {len(ds.matches)}, dropped {dropped} outside [{lo:.0f}, {hi:.0f}] s', flush=True)


def drop_long_train(ds, max_sec):
    """Обучение только на поездках не длиннее max_sec (простои такси на сутки и т.п.).

    Только train: val/test не фильтруются, метрики считаются на всех поездках.
    """
    if not max_sec:
        return
    trips = getattr(ds, 'trip_data', ds)
    y = np.asarray(trips.target_sec)
    keep = [i for i, m in enumerate(ds.matches) if y[m[1]] <= max_sec]
    dropped = len(ds.matches) - len(keep)
    ds.matches = [ds.matches[i] for i in keep]
    if hasattr(ds, 'sequence_lengths'):
        ds.sequence_lengths = [ds.sequence_lengths[i] for i in keep]
    print(f'[filter] train trips longer than {max_sec} s dropped: {dropped}; left {len(ds.matches)}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True, help='распакованный prep_<city>.zip')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--config', default='{}', help='JSON с отличиями от DEFAULTS')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--prefetch-factor', type=int, default=2)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--time-budget-sec', type=float, default=0,
                   help='не начинать эпоху, если она не успеет завершиться')
    p.add_argument('--smoke-batches', type=int, default=0, help='только для проверки кода')
    p.add_argument('--keep-ckpt', action='store_true')
    a = p.parse_args()
    t_start = time.monotonic()
    baseline = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(baseline))
    cfg = dict(DEFAULTS); user = json.loads(a.config)
    unknown = set(user) - set(cfg)
    if unknown:
        raise SystemExit(f'unknown config keys: {sorted(unknown)}')
    cfg.update(user)
    if not (cfg['use_graph'] or cfg['use_map']):
        p.error('At least one modality must be enabled.')
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'config.json').write_text(json.dumps(dict(mode='raster', **cfg), indent=1))
    set_deterministic(cfg['deterministic'])
    # GIFTTE_CUDNN=0 — без cuDNN (обход CUDNN_STATUS_NOT_INITIALIZED). В модели cuDNN нужен
    # только GRU по шагам; без него GRU считается встроенной реализацией torch (медленнее).
    if __import__('os').environ.get('GIFTTE_CUDNN', '1') == '0':
        torch.backends.cudnn.enabled = False
    print(f"[det] cudnn={torch.backends.cudnn.enabled} version={torch.backends.cudnn.version()}", flush=True)
    print(f"[det] deterministic={cfg['deterministic']} "
          f"algorithms={torch.are_deterministic_algorithms_enabled()} "
          f"warn_only={torch.is_deterministic_algorithms_warn_only_enabled()} torch={torch.__version__} "
          f"CUBLAS_WORKSPACE_CONFIG={__import__('os').environ.get('CUBLAS_WORKSPACE_CONFIG')}", flush=True)
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device(a.device)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    use_amp = bool(a.amp and device.type == 'cuda')

    root = a.bundle.resolve()
    graph_dir = root / 'graph'
    prepared = root / 'trips' / 'trips.npz'
    from giftte_lab.memory import mem_stats, start_host_monitor, freeze_for_workers, compact_matches
    start_host_monitor()
    sg, sg_conf = make_subgnn(graph_dir, baseline, cfg, a.out)
    lo, hi = iqr_bounds(prepared, cfg['iqr_k']) if cfg['iqr_k'] else (-np.inf, np.inf)
    t_prep = time.monotonic() - t_start
    print(f'[prep] SubGNN ready in {t_prep:.0f}s mem={mem_stats()}', flush=True)
    bs = cfg['batch_size']
    from giftte_v3.loader import make_loader
    visual = root / 'visual' / 'regnet_embeddings.npy'

    def loader_for(split, shuffle):
        return make_loader(sg, graph_dir, prepared, visual, split, bs, cfg['max_len'], a.workers,
                           sg_conf.PAD_VALUE, shuffle, a.prefetch_factor,
                           use_graph=cfg['use_graph'], use_map=cfg['use_map'])

    train_loader = loader_for('train', True)
    drop_long_train(train_loader.dataset, cfg['max_train_sec'])
    val_loader = loader_for('val', False)
    if cfg['iqr_k']:
        filter_targets(train_loader.dataset, lo, hi, 'train')
        filter_targets(val_loader.dataset, lo, hi, 'val')
    for ld in (train_loader, val_loader):
        compact_matches(ld.dataset)
    freeze_for_workers()
    # Probe the loader before initialization, at the same point in the seeded run.
    next(iter(train_loader))

    graph = np.load(root / 'graph.npz')
    road_attr = graph['node_features']
    train_data = train_loader.dataset
    trip_dim = train_data.trip_features.shape[1] - 2
    step_dim = train_data.step_features.shape[1] - 4
    from giftte_v3.model import GIFTTEExactSubGNN
    duplicated_road_length = detect_duplicated_road_length(prepared, train_data, road_attr)
    if duplicated_road_length is not None:
        step_col, attr_col = duplicated_road_length
        duplicated_road_length = (step_col - 4, attr_col)
    model = GIFTTEExactSubGNN(
        sg, visual_dim=train_data.visual.shape[-1], trip_dim=trip_dim, step_dim=step_dim,
        d_model=cfg['d_model'], nhead=cfg['nhead'], layers=cfg['layers'], dropout=cfg['dropout'],
        step_loss_weight=cfg['step_loss_weight'], max_len=cfg['max_len'],
        huber_delta=cfg['huber_delta'], sec_weight=cfg['sec_weight'], road_attr_dim=road_attr.shape[1],
        modality_dropout=cfg['modality_dropout'], ffn_mult=cfg['ffn_mult'],
        use_graph=cfg['use_graph'], use_map=cfg['use_map'],
        duplicated_road_length=duplicated_road_length,
    )
    print(f"[branches] graph={cfg['use_graph']} map={cfg['use_map']}", flush=True)
    if cfg['iqr_k']:
        model.max_log = float(np.log1p(hi))
    model.to(device)

    indices = np.asarray([m[1] for m in train_data.matches])
    y = np.asarray(train_data.target_sec)[indices].astype(np.float64)
    log_path = np.asarray(train_data.trip_features)[indices, 0].astype(np.float64)
    model.set_tables(
        road_attr=road_attr if cfg['use_graph'] else None,
        speed_bias=float(np.mean(np.log1p(y) - log_path)),
        sec_scale=float(y.mean()),
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[model] trainable params: {n_params}', flush=True)

    opt_kw = dict(lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    # fused AdamW + GradScaler на torch < 2.1 ненадёжен (NaN в весах); там обычный AdamW.
    torch_old = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]) < (2, 1)
    if device.type == 'cuda' and not torch_old and 'fused' in inspect.signature(torch.optim.AdamW).parameters:
        opt_kw['fused'] = True
    print(f"[optim] AdamW fused={opt_kw.get('fused', False)} amp={use_amp}", flush=True)
    optimizer = torch.optim.AdamW([x for x in model.parameters() if x.requires_grad], **opt_kw)
    # torch >= 2.3: torch.amp.GradScaler; torch < 2.3: тот же класс в torch.cuda.amp
    # (в 2.3 torch.cuda.amp.GradScaler(...) — просто алиас torch.amp.GradScaler('cuda', ...)).
    scaler = (torch.amp.GradScaler('cuda', enabled=use_amp) if hasattr(torch.amp, 'GradScaler')
              else torch.cuda.amp.GradScaler(enabled=use_amp))
    total = len(train_loader) * cfg['epochs']
    warm = max(1, int(len(train_loader) * cfg['warmup_epochs']))
    step_sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min((s + 1) / warm,
                      0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, total - warm))))),
    )
    ema = EMA(model, cfg['ema']) if cfg['ema'] else None

    best = float('inf'); history = []; stop = 'epochs'
    es_best = float('inf'); es_epoch = 0
    ckpt = a.out / 'best.pt'
    mb = a.smoke_batches
    for ep in range(1, cfg['epochs'] + 1):
        t0 = time.monotonic()
        tr = run_epoch(model, train_loader, device, 'train', cfg, optimizer, use_amp, scaler, ema,
                       step_sched, max_batches=mb)
        if ema:
            ema.swap()
        with torch.inference_mode():
            va = run_epoch(model, val_loader, device, 'val', cfg, amp=use_amp, max_batches=mb)
        sec = round(time.monotonic() - t0, 1)
        history.append(dict(epoch=ep, train=tr, val=va, seconds=sec, lr=optimizer.param_groups[0]['lr']))
        mem = mem_stats()
        history[-1]['mem'] = mem
        print(f'[epoch {ep}] train_mae={tr["mae"]:.2f} val_mae={va["mae"]:.2f} val_rmse={va["rmse"]:.2f} '
              f'val_mape={va["mape"]:.2f} sec={sec} mem={mem}', flush=True)
        if va['mae'] < best:
            # чекпоинт — строго лучший val MAE
            best = va['mae']
            torch.save(dict(state=model.state_dict(), epoch=ep, val_mae=best), ckpt)
        if va['mae'] < es_best - float(cfg['es_min_delta']):
            es_best = va['mae']; es_epoch = ep
        if ema:
            ema.swap()
        (a.out / 'history.json').write_text(json.dumps(history, indent=1))
        if ep - es_epoch >= cfg['patience']:
            stop = 'patience'
            print(f'[early-stop] epoch {ep}: val MAE did not drop by more than {cfg["es_min_delta"]:g} s '
                  f'for {cfg["patience"]} epochs (ES best epoch {es_epoch}, {es_best:.2f}); '
                  f'checkpoint = best val epoch', flush=True)
            break
        if a.time_budget_sec and time.monotonic() - t_start + 1.3 * sec > a.time_budget_sec:
            stop = 'time_budget'
            break
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state['state'])
    with torch.inference_mode():
        val = run_epoch(model, val_loader, device, 'val', cfg, amp=use_amp, collect=True, max_batches=mb)
    val_rows = val.pop('_rows')
    # Воркеры train/val (persistent) больше не нужны: закрываем до test, иначе
    # пик RAM = три набора воркеров одновременно (Пекин: 11 ГБ из 16).
    import gc
    for ld in (train_loader, val_loader):
        it = getattr(ld, '_iterator', None)
        if it is not None and hasattr(it, '_shutdown_workers'):
            it._shutdown_workers()
    del train_loader, val_loader
    gc.collect()
    # Исходная SubGNN пересоздаёт якоря для test: только после val.
    if cfg['use_graph']:
        model.subgnn.prepare_test_data()
    model.to(device)
    test_loader = loader_for('test', False)
    if cfg['iqr_k']:
        filter_targets(test_loader.dataset, lo, hi, 'test')
    compact_matches(test_loader.dataset)
    freeze_for_workers()
    with torch.inference_mode():
        test = run_epoch(model, test_loader, device, 'test', cfg, amp=use_amp, collect=True, max_batches=mb)
    test_rows = test.pop('_rows')
    for name, rows in (('val', val_rows), ('test', test_rows)):
        with (a.out / f'{name}_predictions.csv').open('w', newline='') as f:
            w = csv.writer(f); w.writerow(['trip_id', 'true_sec', 'pred_sec', 'abs_err_sec'])
            for t, yy, pp in rows:
                w.writerow([t, yy, pp, abs(pp - yy)])
    result = dict(mode='raster', val=val, test=test, best_epoch=state['epoch'], epochs_run=len(history),
                  stop=stop, params=n_params, prep_sec=round(t_prep),
                  total_sec=round(time.monotonic() - t_start),
                  sec_per_epoch=round(float(np.mean([h['seconds'] for h in history])), 1), config=cfg,
                  memory=mem_stats(), shortest_paths=sg.shortest_paths.describe())
    (a.out / 'metrics.json').write_text(json.dumps(result, indent=1))
    if not a.keep_ckpt:
        ckpt.unlink(missing_ok=True)
    print('[RESULT] ' + json.dumps({k: result[k] for k in (
        'val', 'test', 'best_epoch', 'epochs_run', 'stop', 'sec_per_epoch', 'total_sec', 'memory')}), flush=True)


if __name__ == '__main__':
    main()
