"""Ленивые таблицы SubGNN: память графовой ветки не растёт с числом поездок.

SubGNN (src/giftte/subgnn, не меняется) в prepare_data строит на КАЖДУЮ поездку:
  * cc_ids (поездки x 25 x длина компоненты) — узлы связных компонент;
  * N_border (поездки x 25 x размер границы) — 1-hop граница компоненты;
  * anchors_neigh_int / anchors_neigh_border (поездки x 25 x 19 / 69) и
    anchors_pos_int (поездки x 34) — якоря, выбранные ОДИН раз на всё обучение.
На Пекине (95 тыс. поездок) это ~6 ГБ RAM; на 1.7 млн поездок — около 100 ГБ.

Здесь те же сущности вычисляются по запросу для поездок батча:
  * компоненты и границы — по графу (CSR) детерминированно;
  * якоря — тем же законом (равномерно по узлам компоненты / границы / поездки),
    генератор засеян (seed, сплит, слой, номер поездки), поэтому якоря поездки
    фиксированы на всё обучение, как в исходной SubGNN.
Математика encode_subgraph не меняется; меняется только момент вычисления таблиц.
"""
from __future__ import annotations

import types
from collections import OrderedDict

import numpy as np
import torch

SPLIT_CODE = {'train': 1, 'val': 2, 'test': 3}


class TripGraph:
    """Компоненты подграфа поездки и их границы по CSR (0-based узлы)."""

    def __init__(self, ptr, idx, max_components, cache=8192, rank=None):
        self.ptr, self.idx = ptr, idx
        # порядок узлов графа networkx: SubGNN (nx.connected_components + устойчивая
        # сортировка по размеру) при равных размерах ставит раньше компоненту,
        # чей узел раньше в этом порядке — повторяем, чтобы совпадало и отсечение >25
        self.rank = rank
        self.max_components = int(max_components)
        self._cache = OrderedDict()
        self.cache = int(cache)

    def components(self, nodes1):
        """nodes1: 1-based метки поездки -> список массивов (1-based), по размеру убыв."""
        key = tuple(nodes1)
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        # Порядок обхода как у networkx: nx.subgraph(G, nodes) для малого подграфа
        # перебирает узлы в порядке итерации set(nodes) (show_nodes), а
        # nx.connected_components выдаёт компоненты по первому непосещённому узлу.
        order = [v - 1 for v in set(int(x) for x in nodes1)]
        inset = set(order)
        seen, comps = set(), []
        ptr, idx = self.ptr, self.idx
        for s in order:
            if s in seen:
                continue
            stack, comp = [s], []
            seen.add(s)
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in idx[ptr[u]:ptr[u + 1]].tolist():
                    if v in inset and v not in seen:
                        seen.add(v)
                        stack.append(v)
            comps.append(np.sort(np.asarray(comp, np.int64)))  # содержимое; порядок списка сохраняется
        comps.sort(key=len, reverse=True)   # устойчивая, как list.sort в SubGNN
        comps = comps[:self.max_components]
        out = []
        for c in comps:
            nb = np.unique(np.concatenate([idx[ptr[u]:ptr[u + 1]] for u in c.tolist()]).astype(np.int64))
            border = np.setdiff1d(nb, c, assume_unique=True)
            out.append((c + 1, border + 1))
        self._cache[key] = out
        if len(self._cache) > self.cache:
            self._cache.popitem(last=False)
        return out


class LazyCC:
    """Заменяет таблицу {split}_cc_ids: [i] -> (max_components, L_i) LongTensor."""

    def __init__(self, tg, sub_g):
        self.tg, self.sub_g = tg, sub_g

    def __len__(self):
        return len(self.sub_g)

    def __getitem__(self, i):
        comps = self.tg.components(self.sub_g[int(i)])
        L = max(len(c) for c, _ in comps)
        out = torch.zeros((self.tg.max_components, L), dtype=torch.long)
        for k, (c, _) in enumerate(comps):
            out[k, :len(c)] = torch.from_numpy(c)
        return out


class LazyBorder(LazyCC):
    """Заменяет {split}_N_border: [i] -> (max_components, B_i) LongTensor (PAD = 0)."""

    def __getitem__(self, i):
        comps = self.tg.components(self.sub_g[int(i)])
        B = max(1, max(len(b) for _, b in comps))
        out = torch.zeros((self.tg.max_components, B), dtype=torch.long)
        for k, (_, b) in enumerate(comps):
            out[k, :len(b)] = torch.from_numpy(b)
        return out


class LazyAnchors:
    """Заменяет anchors_neigh_int / anchors_neigh_border / anchors_pos_int[split][layer].

    SubGNN индексирует таблицу тензором subgraph_idx формы (B, 1) и делает .squeeze(1).
    """

    def __init__(self, kind, split, layer, tg, sub_g, n, seed):
        self.kind, self.split, self.layer = kind, split, int(layer)
        self.tg, self.sub_g, self.n, self.seed = tg, sub_g, int(n), int(seed)

    def _row(self, i):
        rng = np.random.default_rng([self.seed, SPLIT_CODE[self.split], self.layer,
                                     {'pos': 0, 'int': 1, 'border': 2}[self.kind], int(i)])
        if self.kind == 'pos':
            nodes = np.asarray(self.sub_g[int(i)], np.int64)
            return torch.from_numpy(rng.choice(nodes, self.n, replace=True))
        comps = self.tg.components(self.sub_g[int(i)])
        out = np.zeros((self.tg.max_components, self.n), np.int64)
        for k, (c, b) in enumerate(comps):
            pool = c if self.kind == 'int' else b
            if len(pool):
                out[k] = rng.choice(pool, self.n, replace=True)
        return torch.from_numpy(out)

    _batch = None

    def set_batch(self, idx, rows):
        """Строки якорей для поездок батча, посчитанные заранее в воркерах."""
        self._batch = (list(idx), rows)

    def __getitem__(self, index):
        device = index.device if isinstance(index, torch.Tensor) else None
        flat = torch.as_tensor(index).reshape(-1).cpu().tolist()
        if self._batch is not None and self._batch[0] == flat:
            rows = self._batch[1]
        else:
            rows = torch.stack([self._row(i) for i in flat])
        shape = tuple(torch.as_tensor(index).shape) + tuple(rows.shape[1:])
        rows = rows.reshape(shape)
        return rows.to(device, non_blocking=True) if device is not None else rows


def _lazy_prepare(self, splits):
    from src.giftte.subgnn.anchor_patch_samplers import init_anchors_pos_ext
    hp = self._hparams
    tg = self._lazy_tg
    seed = int(getattr(self, '_lazy_seed', 12))
    for s in splits:
        sub_g = getattr(self, f'{s}_sub_G')
        setattr(self, f'{s}_cc_ids', LazyCC(tg, sub_g))
        setattr(self, f'{s}_N_border', LazyBorder(tg, sub_g))
    self.init_all_embeddings(split='test' if splits == ('test',) else 'train_val', trainable=False)
    L = range(int(hp['n_layers']))
    mk = lambda kind, n: {s: {l: LazyAnchors(kind, s, l, tg, getattr(self, f'{s}_sub_G'), n, seed) for l in L}
                          for s in splits}
    if hp['use_neighborhood']:
        self.anchors_neigh_int = mk('int', hp['n_anchor_patches_N_in'])
        self.anchors_neigh_border = mk('border', hp['n_anchor_patches_N_out'])
    else:
        self.anchors_neigh_int = self.anchors_neigh_border = None
    if hp['use_position']:
        self.anchors_pos_int = mk('pos', hp['n_anchor_patches_pos_in'])
        if splits != ('test',):
            self.anchors_pos_ext = init_anchors_pos_ext(hp, self.networkx_graph, self._device)
    else:
        self.anchors_pos_int = None
        if splits != ('test',):
            self.anchors_pos_ext = None
    if splits != ('test',):
        self.anchors_structure = None
    print(f'[lazy] SubGNN tables for {splits} are computed per batch', flush=True)


def make_lazy(sg, seed=12):
    """Подменяет prepare_data/prepare_test_data экземпляра SubGNN (код SubGNN не меняется)."""
    hp = sg._hparams
    if hp.get('trainable_cc') or hp.get('use_structure'):
        raise ValueError('lazy SubGNN tables need trainable_cc=False and use_structure=False')
    oracle = sg.shortest_paths
    if not getattr(oracle, 'sparse', False):
        raise ValueError('lazy SubGNN tables need shortest_paths_mode=anchors')
    sg._lazy_seed = int(seed)
    # Списки узлов поездок -> CSRList (те же list[int] при чтении). Ленивые таблицы читают
    # их в воркерах DataLoader; Python-списки при этом копировались бы в каждый воркер
    # (счётчики ссылок), а исходные списки больше не держат ~1 ГБ в основном процессе.
    from giftte_lab.memory import CSRList
    for s in ('train', 'val', 'test'):
        sub = getattr(sg, f'{s}_sub_G', None)
        if sub is not None and not isinstance(sub, CSRList):
            setattr(sg, f'{s}_sub_G', CSRList(sub))
    rank = np.empty(oracle.n_nodes, np.int64)
    for pos, label in enumerate(sg.networkx_graph.nodes()):
        rank[int(label) - 1] = pos
    sg._lazy_tg = TripGraph(oracle.ptr, oracle.idx, int(hp.get('max_components', 25)), rank=rank)
    sg.prepare_data = types.MethodType(lambda self: _lazy_prepare(self, ('train', 'val')), sg)
    sg.prepare_test_data = types.MethodType(lambda self: _lazy_prepare(self, ('test',)), sg)


ANCHOR_ATTRS = ('anchors_neigh_int', 'anchors_neigh_border', 'anchors_pos_int')


def worker_anchor_tables(sg, split):
    """{(атрибут, слой): LazyAnchors} сплита — их строки считает воркер DataLoader."""
    out = {}
    for attr in ANCHOR_ATTRS:
        for layer, table in ((getattr(sg, attr, None) or {}).get(split, {}) or {}).items():
            if isinstance(table, LazyAnchors):
                out[(attr, layer)] = table
    return out
