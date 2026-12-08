"""
src/giftte/distances.py
=======================
Расстояния «компонента -> все узлы графа» для канала position/neighborhood.

Зачем. ``SubgraphDataset`` для каждой компоненты подграфа берёт минимальное
расстояние до каждого узла графа и превращает его в сходство
``1 / (min_sp + 1)``. The paper configuration uses the anchor distance tables
in ``anchor_sims.py``. The shared SubGNN distance interface also supports:

``matrix``
    Как было: ``np.load`` целиком в RAM. Самый быстрый доступ, но нужен
    ``shortest_path_matrix.npy`` и N²·4 Б памяти.
``mmap``
    Тот же файл, но через ``mmap_mode='r'``: из него читаются только строки
    нужных узлов, остальное остаётся на диске и живёт в page cache. Ответы
    побитово те же, что у ``matrix``, а резидентная память почти не растёт —
    на машине, где матрица не влезает в RAM, это самый дешёвый выход.
``components``
    Exact mmap cache with one distance row per unique connected component
    occurring in ``subgraphs.pth``. Identical node sets are computed once and
    reused by every trip and epoch; the dense N x N matrix is not required.
``bfs``
    Матрица не нужна вовсе: расстояния считаются на лету многоисточниковым
    поиском по разреженной матрице смежности (scipy). Память — это сам граф
    (единицы МБ), то есть единственный режим, который масштабируется на Omsk и
    Beijing, где файл не собрать и не хранить. Платим временем; помогает кэш
    (``cache_size``) и ``trainer.num_workers``, потому что считается это в
    воркерах DataLoader.

Все четыре режима дают одинаковые значения: расстояния целочисленные и в рёбрах.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

MODES = ("matrix", "mmap", "components", "bfs", "anchors")


class DistanceOracle:
    """Общий интерфейс: ``min_distance(nodes)`` -> вектор длины ``n_nodes``."""

    n_nodes: int

    def min_distance(self, nodes0: np.ndarray) -> np.ndarray:
        """Минимальное расстояние от набора узлов (0-based) до каждого узла."""
        raise NotImplementedError

    def describe(self) -> str:
        raise NotImplementedError


class MatrixOracle(DistanceOracle):
    """Плотная матрица: в RAM (``mmap=False``) или на диске (``mmap=True``)."""

    def __init__(self, path: Path, mmap: bool = False, cache_size: int = 0):
        self.path = Path(path)
        self.mmap = bool(mmap)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Не найдена матрица кратчайших путей: {self.path}\n"
                f"Соберите её (python builders/make_shortest_paths.py --graph-dir ...) "
                f"или переключитесь на режим без матрицы: "
                f"model.subgnn.shortest_paths_mode=bfs"
            )
        self.matrix = np.load(self.path, mmap_mode="r" if self.mmap else None)
        if self.matrix.ndim != 2 or self.matrix.shape[0] != self.matrix.shape[1]:
            raise ValueError(f"{self.path}: ожидалась квадратная матрица, "
                             f"получено {self.matrix.shape}")
        self.n_nodes = int(self.matrix.shape[0])
        self.cache_size = max(0, int(cache_size))
        self._cache: "OrderedDict[bytes, np.ndarray]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def min_distance(self, nodes0: np.ndarray) -> np.ndarray:
        nodes0 = np.unique(np.asarray(nodes0, dtype=np.int64))
        key = nodes0.tobytes() if self.cache_size else None
        if key is not None:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self.hits += 1
                return cached

        self.misses += 1
        # Для mmap это читает только нужные строки; для обычного массива — вид.
        rows = self.matrix[nodes0]
        distances = np.asarray(rows, dtype=np.float32).min(axis=0)
        if key is not None:
            self._cache[key] = distances
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return distances

    def describe(self) -> str:
        gigabytes = self.n_nodes ** 2 * self.matrix.dtype.itemsize / 1e9
        where = "на диске (mmap)" if self.mmap else "в RAM"
        cache = f", LRU на {self.cache_size} компонент" if self.cache_size else ", без LRU"
        return (f"матрица {self.n_nodes}x{self.n_nodes} {self.matrix.dtype} "
                f"{where}, {gigabytes:.1f} ГБ{cache}")


class ComponentCacheOracle(DistanceOracle):
    """Exact precomputed ``component -> all graph nodes`` distance rows."""

    def __init__(self, root, fallback=None):
        import json
        self.root = Path(root)
        self.fallback = fallback
        self.fallback_misses = 0
        metadata_path = self.root / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Component-distance cache not found: {metadata_path}. Run "
                "builders/giftte_precompute_component_distances.py first.")
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not self.metadata.get("complete"):
            raise ValueError(f"Component-distance cache is incomplete: {self.root}")
        self._open()

    def _open(self):
        self.distances = np.load(self.root / "distances.npy", mmap_mode="r")
        flat = np.load(self.root / "component_nodes.npy", mmap_mode="r")
        offsets = np.load(self.root / "component_offsets.npy", mmap_mode="r")
        if self.distances.ndim != 2 or len(offsets) != len(self.distances) + 1:
            raise ValueError(f"Malformed component-distance cache: {self.root}")
        self.n_nodes = int(self.distances.shape[1])
        if self.n_nodes != int(self.metadata.get("graph_nodes", -1)):
            raise ValueError("Component-distance cache graph size disagrees with metadata")
        self._index = {}
        for index in range(len(self.distances)):
            nodes = np.asarray(flat[int(offsets[index]):int(offsets[index + 1])],
                               dtype=np.int32)
            key = nodes.tobytes()
            if key in self._index:
                raise ValueError("Component-distance cache contains duplicate components")
            self._index[key] = index

    def __getstate__(self):
        state = self.__dict__.copy()
        state["distances"] = None
        state["_index"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open()

    def min_distance(self, nodes0: np.ndarray) -> np.ndarray:
        nodes = np.unique(np.asarray(nodes0, dtype=np.int64))
        if len(nodes) == 0 or nodes.min() < 0 or nodes.max() >= self.n_nodes:
            raise ValueError("Component nodes are empty or outside the graph range")
        key = nodes.astype(np.int32, copy=False).tobytes()
        index = self._index.get(key)
        if index is None:
            if self.fallback is not None:
                self.fallback_misses += 1
                if self.fallback_misses == 1:
                    print(
                        "[component-cache] a runtime component is absent from the "
                        "offline cache; using exact on-demand BFS for cache misses",
                        flush=True,
                    )
                return self.fallback.min_distance(nodes)
            raise KeyError(
                "Component is absent from the precomputed cache. The cache and "
                "subgraphs.pth were likely built from different datasets.")
        return np.asarray(self.distances[index], dtype=np.float32)

    def describe(self) -> str:
        gigabytes = self.distances.size * self.distances.dtype.itemsize / 1e9
        return (f"component cache {len(self.distances)}x{self.n_nodes} "
                f"{self.distances.dtype} on disk (mmap), {gigabytes:.2f} GB, "
                f"dedup={self.metadata.get('deduplication_ratio', 1.0):.2f}x"
                + (", exact BFS fallback enabled" if self.fallback is not None else ""))


class BFSOracle(DistanceOracle):
    """Расстояния на лету: многоисточниковый обход по матрице смежности.

    Матрица N×N не нужна ни на диске, ни в памяти — только сам граф.
    """

    def __init__(self, adjacency, cache_size: int = 0):
        from scipy.sparse import csr_matrix

        self.adjacency = csr_matrix(adjacency)
        if self.adjacency.shape[0] != self.adjacency.shape[1]:
            raise ValueError("BFSOracle: матрица смежности должна быть квадратной")
        self.n_nodes = int(self.adjacency.shape[0])
        self.cache_size = max(0, int(cache_size))
        self._cache: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    @classmethod
    def from_networkx(cls, graph, n_nodes: int, cache_size: int = 0,
                      one_based: bool = True):
        """Матрица смежности из графа SubGNN.

        ``one_based``: после ``read_data`` узлы networkx пронумерованы с 1
        (SubGNN резервирует 0 под PAD_VALUE), а датасет работает с 0-based,
        поэтому здесь нумерация сдвигается обратно.
        """
        from scipy.sparse import csr_matrix

        shift = 1 if one_based else 0
        edges = np.fromiter(
            (node for edge in graph.edges() for node in edge),
            dtype=np.int64, count=2 * graph.number_of_edges()).reshape(-1, 2) - shift
        if len(edges) and (edges.min() < 0 or edges.max() >= n_nodes):
            raise ValueError(
                f"BFSOracle: идентификаторы узлов выходят за 0..{n_nodes - 1} "
                f"(получено {edges.min()}..{edges.max()}). Узлы графа обязаны быть "
                f"целыми подряд — см. GIFTTE_DATA_FORMAT.md.")
        rows = np.concatenate([edges[:, 0], edges[:, 1]])
        cols = np.concatenate([edges[:, 1], edges[:, 0]])
        data = np.ones(len(rows), dtype=np.float32)
        adjacency = csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes))
        return cls(adjacency, cache_size=cache_size)

    def min_distance(self, nodes0: np.ndarray) -> np.ndarray:
        from scipy.sparse.csgraph import dijkstra

        nodes0 = np.unique(np.asarray(nodes0, dtype=np.int64))
        key = nodes0.tobytes() if self.cache_size else None
        if key is not None:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self.hits += 1
                return cached

        self.misses += 1
        # min_only=True даёт сразу минимум по всем источникам за один проход.
        # Веса рёбер единичные, поэтому значения — число рёбер, как в матрице.
        distances = dijkstra(self.adjacency, directed=False, indices=nodes0,
                             min_only=True).astype(np.float32)
        # Недостижимое -> 0, как в матрице от builders (см. GIFTTE_DATA_FORMAT.md).
        np.nan_to_num(distances, copy=False, posinf=0.0, neginf=0.0)

        if key is not None:
            self._cache[key] = distances
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return distances

    def describe(self) -> str:
        megabytes = (self.adjacency.data.nbytes + self.adjacency.indices.nbytes
                     + self.adjacency.indptr.nbytes) / 1e6
        return (f"на лету по графу {self.n_nodes} узлов / "
                f"{self.adjacency.nnz // 2} рёбер ({megabytes:.1f} МБ), "
                f"кэш на {self.cache_size} компонент" if self.cache_size else
                f"на лету по графу {self.n_nodes} узлов / "
                f"{self.adjacency.nnz // 2} рёбер ({megabytes:.1f} МБ), без кэша")


def build_oracle(mode: str, matrix_path, graph=None, n_nodes: Optional[int] = None,
                 cache_size: int = 0) -> DistanceOracle:
    """Оракул по режиму из ``model.subgnn.shortest_paths_mode``."""
    mode = str(mode).lower()
    if mode not in MODES:
        raise ValueError(f"shortest_paths_mode={mode!r}: допустимы {', '.join(MODES)}")
    if mode == "matrix":
        return MatrixOracle(matrix_path, mmap=False, cache_size=cache_size)
    if mode == "mmap":
        return MatrixOracle(matrix_path, mmap=True, cache_size=cache_size)
    if mode == "anchors":
        # Точные сходства только для якорей, которые SubGNN реально читает
        # (src/giftte/anchor_sims.py): без строк длины N ни на диске, ни в батче.
        from .anchor_sims import AnchorOracle
        if graph is None or n_nodes is None:
            raise ValueError("shortest_paths_mode=anchors: нужен граф SubGNN")
        return AnchorOracle(Path(matrix_path).parent, graph, n_nodes)
    if mode == "components":
        fallback = None
        if graph is not None and n_nodes is not None:
            fallback = BFSOracle.from_networkx(
                graph, n_nodes, cache_size=cache_size, one_based=True)
        return ComponentCacheOracle(
            Path(matrix_path).parent / "component_distances", fallback=fallback)
    if graph is None or n_nodes is None:
        raise ValueError("shortest_paths_mode=bfs: нужен граф для матрицы смежности")
    return BFSOracle.from_networkx(graph, n_nodes, cache_size=cache_size)
