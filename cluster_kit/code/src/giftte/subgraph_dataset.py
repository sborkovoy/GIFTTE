"""
src/giftte/subgraph_dataset.py
==============================
Графовая ветка GIF-TTE.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch.utils.data import Dataset

import numpy as np

from .distances import DistanceOracle
from .subgnn.config import PAD_VALUE as DEFAULT_PAD_VALUE


class _TensorOracle(DistanceOracle):
    """Обёртка над готовым тензором/массивом N×N."""

    def __init__(self, matrix):
        self.matrix = matrix
        self.n_nodes = int(matrix.shape[0])

    def min_distance(self, nodes0):
        rows = self.matrix[torch.as_tensor(np.asarray(nodes0), dtype=torch.long)]
        return rows.min(dim=0)[0].numpy().astype(np.float32)

    def describe(self) -> str:
        return f"матрица {self.n_nodes}x{self.n_nodes} (передана напрямую)"


def _as_oracle(shortest_paths):
    if isinstance(shortest_paths, DistanceOracle):
        return shortest_paths
    return _TensorOracle(shortest_paths)


class SubgraphDataset(Dataset):
    """Подграфы маршрутов + предвычисленные сходства для SubGNN.

    ``__getitem__`` возвращает кортеж в том же порядке, что и апстримный SubGNN:
    ``(subgraph_ids, cc_ids, N_border, NP_sim, I_S_sim, B_S_sim, idx, label)``.

    ``idx`` — позиция внутри сплита; SubGNN использует её как индекс в таблицах
    ``{train,val,test}_*_cc_embed``, поэтому оборачивать датасет в ``Subset``
    безопасно: внутренний датасет получает исходный индекс, и соответствие
    строк таблицам эмбеддингов сохраняется.
    """

    def __init__(self, subgraph_list: Sequence, labels, cc_ids, N_border,
                 shortest_paths, multilabel: bool = False,
                 multilabel_binarizer=None, pad_value: int = DEFAULT_PAD_VALUE,
                 trip_ids: Optional[Sequence[str]] = None):
        self.subgraph_list = subgraph_list
        self.cc_ids = cc_ids                  # (n_subgraphs, max_n_cc, max_cc_len)
        self.labels = labels
        self.N_border = N_border
        # Оракул расстояний (src/giftte/distances.py): плотная матрица в RAM,
        # она же через mmap, или обход графа на лету. Старый вызов передавал сюда
        # готовый тензор N×N — он тоже принимается, чтобы не ломать внешний код.
        self.distances = _as_oracle(shortest_paths)
        self.shortest_paths = shortest_paths  # (num_nodes, num_nodes) или оракул
        self.multilabel = multilabel
        self.multilabel_binarizer = multilabel_binarizer
        self.pad_value = int(pad_value)
        self.trip_ids = list(trip_ids) if trip_ids is not None else None

        if self.trip_ids is not None and len(self.trip_ids) != len(self.subgraph_list):
            raise ValueError(
                f"trip_ids ({len(self.trip_ids)}) не совпадает с числом подграфов "
                f"({len(self.subgraph_list)})"
            )

    def __len__(self) -> int:
        return len(self.subgraph_list)

    def __getitem__(self, idx: int):
        subgraph_ids = torch.LongTensor(self.subgraph_list[idx])
        cc_ids = self.cc_ids[idx]             # (max_n_cc, max_cc_len)
        if getattr(self.distances, "sparse", False):
            # shortest_paths_mode=anchors: только те сходства, которые SubGNN читает
            # (src/giftte/anchor_sims.py); в батче их соберёт LazySims.
            N_border = self.N_border[idx] if self.N_border is not None else None
            sim = self.distances.sample_sims(
                self.subgraph_list[idx], cc_ids.numpy(),
                N_border.numpy() if N_border is not None else None, self.pad_value)
            tables = getattr(self, "lazy_anchor_tables", None)
            if tables:
                sim.idx = int(idx)
                sim.anchors = {k: t._row(idx) for k, t in tables.items()}
            label = torch.FloatTensor([self.labels[idx]])
            return (subgraph_ids, cc_ids, N_border, sim, None, None,
                    torch.LongTensor([idx]), label)
        n_nodes = self.distances.n_nodes
        max_n_cc = cc_ids.shape[0]

        # neigh_pos_similarity: близость каждого узла графа к компоненте подграфа
        sim = torch.zeros(max_n_cc, n_nodes)
        for c in range(max_n_cc):
            comp = cc_ids[c]                  # индексы узлов от 1 до N, 0 = PAD_VALUE
            non_padded = comp[comp != self.pad_value] - 1   # в 0-based
            if len(non_padded) == 0:
                sim[c] = self.pad_value
            else:
                min_sp = self.distances.min_distance(non_padded.numpy())
                sim[c] = torch.from_numpy(1.0 / (min_sp + 1.0))

        N_border = self.N_border[idx] if self.N_border is not None else None
        label = torch.FloatTensor([self.labels[idx]])       # регрессия
        idx_tensor = torch.LongTensor([idx])
        # I_S_sim / B_S_sim — структурный канал, он выключен (use_structure: false)
        return (subgraph_ids, cc_ids, N_border, sim, None, None, idx_tensor, label)
