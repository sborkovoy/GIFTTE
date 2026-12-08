"""Train GIFTTE on EXACT original SubGNN, Rome trips and frozen RegNet features.

Run from anywhere using --baseline-hydra /path/MSU-TTE/_hydra.
Original SubGNN *source files are never modified*.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
from functools import partial
import csv, json, random, sys, time
import inspect
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .model import GIFTTEExactSubGNN
from .data import AlignedSubGNNTrips, collate_exact, to_device


def make_subgnn(project_root, config_model, seed, batch_size, lr, save_dir,
                shortest_paths_mode, shortest_paths_cache):
    from omegaconf import OmegaConf
    from src.giftte.subgnn_bridge import bind_subgnn
    cfg = OmegaConf.create(dict(model=OmegaConf.load(str(config_model)),seed=seed,
                            trainer=dict(batch_size=batch_size,lr=lr,grad_clip_norm=5.0,
                                         save_dir=str(save_dir))))
    params = OmegaConf.to_container(cfg.model.subgnn.hparams,resolve=True)
    if shortest_paths_mode:
        params['shortest_paths_mode'] = shortest_paths_mode
    params['shortest_paths_cache'] = int(shortest_paths_cache)
    # No changes to hparams controlling SubGNN channels and anchor patches.
    if params.get('train_subset_size'):
        raise ValueError('train_subset_size is incompatible with exact trip_id alignment')
    sg_cls, conf = bind_subgnn(project_root=str(project_root))
    p=cfg.model.subgnn
    sg=sg_cls(hparams=params,graph_path=str(p.graph_path),subgraph_path=str(p.subgraph_path),
           embedding_path=str(p.embedding_path),similarities_path=str(p.similarities_path),
           shortest_paths_path=str(p.shortest_paths_path),degree_dict_path=str(p.degree_dict_path),
           ego_graph_path=str(p.ego_graph_path))
    sg.prepare_data()
    return sg, conf


def make_loader(subgnn, graph_dir, prepared, visual, split, batch_size, max_len, workers,
                pad_value, shuffle, prefetch_factor=2, *, strict_modalities=False,
                use_graph=True, use_map=True, visual_route_geometry=False):
    from src.giftte.alignment import parse_subgraph_lines
    from src.giftte.subgraph_dataset import SubgraphDataset
    from src.giftte.anchor_sims import register_landmarks
    path=graph_dir/'subgraphs.pth'
    rows=parse_subgraph_lines(path)
    graph_ds = None
    if not strict_modalities or use_graph:
        register_landmarks(subgnn)
        if split=='test' and not hasattr(subgnn,'test_cc_ids'):
            raise RuntimeError('Call SubGNN.prepare_test_data() AFTER training, before test')
        from giftte_lab.memory import CSRList  # те же списки узлов, без копирования в воркеры
        from giftte_lab.lazy_subgnn import worker_anchor_tables
        sub_g=getattr(subgnn,f'{split}_sub_G')
        graph_ds=SubgraphDataset(sub_g if isinstance(sub_g,CSRList) else CSRList(sub_g),
                 getattr(subgnn,f'{split}_sub_G_label'),getattr(subgnn,f'{split}_cc_ids'),
                 getattr(subgnn,f'{split}_N_border'),subgnn.shortest_paths,
                 pad_value=pad_value)
        graph_ds.lazy_anchor_tables=worker_anchor_tables(subgnn,split)
    ds=AlignedSubGNNTrips(graph_ds,rows,prepared,visual,split,max_len=max_len,
                         use_map=not strict_modalities or use_map,
                         visual_route_geometry=visual_route_geometry)
    kwargs=dict(dataset=ds,batch_size=batch_size,shuffle=shuffle,
           collate_fn=partial(collate_exact, pad_value=pad_value, strict_modalities=strict_modalities,
                              use_graph=use_graph, use_map=use_map,
                              visual_route_geometry=visual_route_geometry),
           num_workers=workers,pin_memory=torch.cuda.is_available(),
           persistent_workers=bool(workers))
    if workers:
        kwargs['prefetch_factor']=int(prefetch_factor)
    return DataLoader(**kwargs)


def run_epoch(model,loader,device,split,optimizer=None,grad_clip=5.,amp=False,scaler=None,
              collect_trip_ids=False):
    model.train(optimizer is not None)
    preds,labels=[],[]
    trip_ids=[]
    loss_total=torch.zeros((),device=device,dtype=torch.float32);count=0
    for batch in loader:
        if optimizer is not None:
            # Release previous gradients before allocating the next forward graph.
            optimizer.zero_grad(set_to_none=True)
        batch=to_device(batch,device)
        with torch.set_grad_enabled(optimizer is not None):
            amp_context = (torch.autocast(device_type='cuda', dtype=torch.float16)
                           if amp else nullcontext())
            with amp_context:
                o=model(batch,split=split)
                loss=model.compute_loss(batch,o)
            if optimizer is not None:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),grad_clip)
                    optimizer.step()
        n=o['pred_sec'].numel()
        # Keep tiny epoch outputs on device and synchronize only once per epoch.
        loss_total+=loss.detach().float()*n; count+=n
        preds.append(o['pred_sec'].detach().float())
        labels.append(batch['y_sec'].flatten().detach().float())
        if collect_trip_ids:
            trip_ids.extend(batch['trip_ids'])
    if not count: raise ValueError(f'No samples in {split}')
    p=torch.cat(preds).cpu().numpy();y=torch.cat(labels).cpu().numpy()
    absolute_error=np.abs(p-y)
    mae=float(absolute_error.mean())
    rmse=float(np.sqrt(np.square(p-y).mean()))
    # Report MAPE in percent.  The one-second floor matches the rest of the
    # project (src.common.mape_loss) and keeps the metric finite for malformed
    # or rounded-to-zero targets without changing the optimization loss.
    mape=float((absolute_error/np.maximum(np.abs(y),1.0)).mean()*100.0)
    result={'loss':float(loss_total.cpu())/count,'mae':mae,'rmse':rmse,'mape':mape}
    if collect_trip_ids:
        result['_trip_ids']=trip_ids
        result['_pred_sec']=p.tolist()
        result['_true_sec']=y.tolist()
    return result


def _build_shortest_paths(graph_dir, dtype, chunk, limit_gb, verify_samples, seed):
    """Build the reusable NxN artifact without touching SubGNN sources."""
    from builders.giftte_make_shortest_paths import (
        build, check_connected, read_graph, verify,
    )
    edge_list = graph_dir/'edge_list.txt'
    out_path = graph_dir/'shortest_path_matrix.npy'
    graph = read_graph(edge_list)
    check_connected(graph)
    n = graph.number_of_nodes()
    size_gb = n*n*np.dtype(dtype).itemsize/1e9
    if size_gb > float(limit_gb):
        raise ValueError(
            f'shortest-path matrix would occupy {size_gb:.2f} GB, above '
            f'--shortest-paths-limit-gb={limit_gb}. Increase the explicit limit '
            'only if the graph directory has enough free disk space.')
    tmp_path = out_path.with_name(out_path.name+'.building.npy')
    if tmp_path.exists():
        raise FileExistsError(f'Incomplete build marker exists: {tmp_path}')
    try:
        print(f'[sp] precomputing {n}x{n} {dtype} matrix ({size_gb:.2f} GB)',flush=True)
        build(graph,tmp_path,dtype,int(chunk),use_scipy=True)
        if verify_samples:
            verify(tmp_path,graph,int(verify_samples),int(seed))
        tmp_path.replace(out_path)
    except BaseException:
        # A partial dense matrix is not a valid cache. Keep cleanup tightly scoped
        # to the known sibling temporary file.
        tmp_path.unlink(missing_ok=True)
        raise
    print(f'[sp] reusable mmap matrix saved to {out_path}',flush=True)
    return out_path


def resolve_shortest_paths_mode(args):
    """Prefer an exact component cache, then a dense mmap, then on-demand BFS."""
    matrix_path = args.graph_dir.resolve()/'shortest_path_matrix.npy'
    component_metadata = args.graph_dir.resolve()/'component_distances'/'metadata.json'
    if args.precompute_shortest_paths and not matrix_path.exists():
        _build_shortest_paths(
            args.graph_dir.resolve(), args.shortest_paths_dtype,
            args.shortest_paths_chunk, args.shortest_paths_limit_gb,
            args.shortest_paths_verify_samples, args.seed)
    if args.shortest_paths_mode == 'auto':
        component_ready = False
        if component_metadata.is_file():
            try:
                component_ready = bool(json.loads(
                    component_metadata.read_text(encoding='utf-8')).get('complete'))
            except (OSError, ValueError, TypeError):
                component_ready = False
        mode = ('components' if component_ready else
                ('mmap' if matrix_path.exists() else 'bfs'))
        if mode == 'bfs':
            print(
                f'[sp] auto fallback: complete component cache not found at '
                f'{component_metadata}; dense matrix not found at {matrix_path}',
                flush=True)
    else:
        mode = args.shortest_paths_mode
    if mode in ('matrix','mmap') and not matrix_path.is_file():
        raise FileNotFoundError(
            f'{mode} requested but {matrix_path} does not exist. Use '
            '--precompute-shortest-paths once, or select --shortest-paths-mode bfs.')
    if mode == 'components' and not component_metadata.is_file():
        raise FileNotFoundError(
            f'components requested but {component_metadata} does not exist. Run '
            'builders/giftte_precompute_component_distances.py first.')
    print(f'[sp] training mode={mode}; component LRU={args.shortest_paths_cache}',flush=True)
    return mode


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,
                   help='self-contained directory from builders/giftte_build_bundle.py')
    p.add_argument('--verify-bundle',action='store_true',
                   help='verify all SHA-256 checksums before training (can take time)')
    p.add_argument('--baseline-hydra',type=Path,
                   help='Original _hydra folder, containing unmodified src/giftte/subgnn/')
    p.add_argument('--graph-dir',type=Path,
                   help='Original SubGNN graph artifacts: edge_list.txt, subgraphs.pth, '
                        'graphsaint_gcn_embeddings.pth, node_features.npy, etc')
    p.add_argument('--prepared',type=Path,help='Previously prepared Rome trips.npz')
    p.add_argument('--visual',type=Path,help='Frozen pretrained RegNet cache visual.npy')
    p.add_argument('--out',type=Path,default=Path('runs/exact_subgnn'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed',type=int,default=12)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--patience',type=int,default=8)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--weight-decay',type=float,default=1e-5)
    p.add_argument('--max-len',type=int,default=192)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--prefetch-factor',type=int,default=2)
    p.add_argument('--d-model',type=int,default=256)
    p.add_argument('--layers',type=int,default=3)
    p.add_argument('--freeze-subgnn',action='store_true')
    p.add_argument('--shortest-paths-mode',default='auto',
                   choices=('auto','matrix','mmap','components','bfs'),
                   help='auto prefers component cache, then matrix mmap, otherwise BFS')
    p.add_argument('--shortest-paths-cache',type=int,default=256,
                   help='LRU component-distance vectors per loader process (0 disables)')
    p.add_argument('--precompute-shortest-paths',action='store_true',
                   help='build shortest_path_matrix.npy once before model creation')
    p.add_argument('--shortest-paths-dtype',default='uint16',
                   choices=('uint8','uint16','float32','float64'))
    p.add_argument('--shortest-paths-chunk',type=int,default=256)
    p.add_argument('--shortest-paths-limit-gb',type=float,default=16.0)
    p.add_argument('--shortest-paths-verify-samples',type=int,default=20)
    p.add_argument('--amp',action=argparse.BooleanOptionalAction,default=True,
                   help='CUDA float16 autocast + GradScaler (default: enabled on CUDA)')
    a=p.parse_args()
    if a.bundle is not None:
        from .bundle import load_bundle
        _root,_manifest,bundle_paths=load_bundle(a.bundle,a.verify_bundle)
        if any(value is not None for value in (a.graph_dir,a.prepared,a.visual)):
            p.error('--bundle cannot be combined with --graph-dir/--prepared/--visual')
        if 'visual' not in bundle_paths:
            p.error('This is a vector bundle; run python -m giftte_vector.train --bundle ...')
        a.graph_dir=bundle_paths['graph_dir']
        a.prepared=bundle_paths['prepared']
        a.visual=bundle_paths['visual']
        print(f'[bundle] loaded {_root}',flush=True)
    elif not all((a.graph_dir,a.prepared,a.visual)):
        p.error('use --bundle, or provide --graph-dir --prepared --visual')
    a.out.mkdir(parents=True,exist_ok=True)
    baseline=(a.baseline_hydra or Path(__file__).resolve().parents[1]).resolve()
    if not (baseline/'src/giftte/subgnn/encoder.py').is_file():
        p.error('Could not find supplied original SubGNN at --baseline-hydra')
    sys.path.insert(0,str(baseline))
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    torch.set_num_threads(min(torch.get_num_threads(),8))
    if a.device=='cpu' and torch.cuda.is_available():
        p.error('Original SubGNN constructs anchors on CUDA when available; '
                'for CPU-only runs hide CUDA via CUDA_VISIBLE_DEVICES=')
    device=torch.device(a.device)
    if device.type=='cuda':
        torch.set_float32_matmul_precision('high')
    shortest_paths_mode=resolve_shortest_paths_mode(a)
    use_amp=bool(a.amp and device.type=='cuda')
    if a.amp and not use_amp:
        print('[amp] requested but CUDA is not selected; running FP32',flush=True)
    else:
        print(f'[amp] enabled={use_amp}',flush=True)
    sg,sg_config=make_subgnn(a.graph_dir.resolve(),baseline/'conf/model/giftte.yaml',
                a.seed,a.batch_size,a.lr,a.out,shortest_paths_mode,a.shortest_paths_cache)
    loaders={s:make_loader(sg,a.graph_dir.resolve(),a.prepared,a.visual,s,a.batch_size,
                           a.max_len,a.workers,sg_config.PAD_VALUE,s=='train',a.prefetch_factor)
             for s in ('train','val')}
    batch0=next(iter(loaders['train']))
    model=GIFTTEExactSubGNN(sg,visual_dim=batch0['seq'].size(-1),
             trip_dim=batch0['trip_features'].size(-1),step_dim=batch0['step_features'].size(-1),
             d_model=a.d_model,layers=a.layers,freeze_subgnn=a.freeze_subgnn,
             max_len=a.max_len).to(device)
    optimizer_kwargs=dict(lr=a.lr,weight_decay=a.weight_decay)
    if device.type=='cuda' and 'fused' in inspect.signature(torch.optim.AdamW).parameters:
        optimizer_kwargs['fused']=True
    optimizer=torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],
                                **optimizer_kwargs)
    scaler=torch.amp.GradScaler('cuda',enabled=use_amp)
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',patience=3,factor=.5)
    best=float('inf');stale=0;history=[]
    for ep in range(1,a.epochs+1):
        t0=time.monotonic()
        tr=run_epoch(model,loaders['train'],device,'train',optimizer,
                     amp=use_amp,scaler=scaler)
        with torch.inference_mode():
            va=run_epoch(model,loaders['val'],device,'val',amp=use_amp)
        sch.step(va['mae'])
        history.append({'epoch':ep,'train':tr,'val':va,'seconds':round(time.monotonic()-t0,2)})
        print(
            f'[epoch {ep}] train_mae={tr["mae"]:.2f}s '
            f'train_mape={tr["mape"]:.2f}% '
            f'val_mae={va["mae"]:.2f}s val_mape={va["mape"]:.2f}%',
            flush=True)
        if va['mae'] < best:
            best=va['mae'];stale=0
            torch.save(dict(state=model.state_dict(),val_mae=best,val_mape=va['mape'],epoch=ep),
                       a.out/'best.pt')
        else: stale+=1
        (a.out/'history.json').write_text(json.dumps(history,indent=2))
        if stale>=a.patience:break
    # Recreate test anchors *only after* training, otherwise original SubGNN
    # overwrites the train/val anchor sets.
    model.load_state_dict(torch.load(a.out/'best.pt',map_location=device,weights_only=False)['state'])
    model.subgnn.prepare_test_data()
    model.to(device)
    test_loader=make_loader(sg,a.graph_dir.resolve(),a.prepared,a.visual,'test',
                            a.batch_size,a.max_len,a.workers,sg_config.PAD_VALUE,False,
                            a.prefetch_factor)
    with torch.inference_mode():
        result=run_epoch(model,test_loader,device,'test',amp=use_amp,collect_trip_ids=True)
    prediction_rows=list(zip(result.pop('_trip_ids'),result.pop('_true_sec'),
                             result.pop('_pred_sec')))
    (a.out/'test_metrics.json').write_text(json.dumps(result,indent=2))
    with (a.out/'test_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['trip_id','true_sec','pred_sec','abs_err_sec'])
        for trip,y,pred in prediction_rows:
            w.writerow([trip,y,pred,abs(pred-y)])
    print('best_val_mae',best,'test',result,flush=True)

if __name__=='__main__': main()
