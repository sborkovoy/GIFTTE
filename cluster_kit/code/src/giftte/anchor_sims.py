"""Exact SubGNN similarities without N-wide distance rows ("anchors" mode).

SubGNN (src/giftte/subgnn, not modified) reads ``NP_sim[component, anchor]`` only
for anchors of four kinds, all fixed when SubGNN prepares its data:

* position internal anchors and neighborhood internal anchors are nodes of the
  same subgraph (trip);
* neighborhood border anchors are nodes of the component's 1-hop border, i.e.
  exactly one hop away from the component;
* position external anchors are one global set of nodes (``anchors_pos_ext``).

So instead of a ``component x all graph nodes`` row per component (component
cache: unique components x N on disk; per batch: batch x components x N) we keep

* exact hop distances between the distinct nodes of every trip
  (``graph/trip_distances.npz``, built by ``builders/giftte_trip_distances.py``),
* one BFS row per global anchor (anchors x N, uint16),

and hand SubGNN a lazy ``(batch, components, N)`` object that answers exactly the
entries it indexes.  Every value SubGNN reads is identical to the dense path:
``1 / (min hop distance + 1)``.  Memory is O(sum n_trip^2 + anchors * N) for the
whole run and O(batch * components * K) per batch, K ~ trip + border + anchors.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

try:  # numba is required for building tables; loading works without it
    import numba as nb
except ImportError:  # pragma: no cover
    nb = None

UNREACHABLE = np.iinfo(np.uint16).max
FORMAT = "giftte-trip-distances"
VERSION = 1


# ---------------------------------------------------------------- numba kernels
if nb is not None:
    @nb.njit(cache=True)
    def _bfs_full(ptr, idx, src, out):
        """Hop distances from ``src`` to every node (uint16, UNREACHABLE if none)."""
        n = len(ptr) - 1
        out[:] = UNREACHABLE
        queue = np.empty(n, np.int32)
        out[src] = 0
        queue[0] = src
        head = 0
        tail = 1
        while head < tail:
            u = queue[head]
            head += 1
            du = out[u]
            for k in range(ptr[u], ptr[u + 1]):
                v = idx[k]
                if out[v] == UNREACHABLE:
                    out[v] = du + 1
                    queue[tail] = v
                    tail += 1

    @nb.njit(cache=True)
    def _trip_block(ptr, idx, nodes, out, dist, queue, is_t):
        """Exact distances between all pairs of ``nodes`` (row-major n x n into out).

        BFS from every node stops as soon as all trip nodes are reached, so the
        cost is the ball that covers the trip, not the whole graph.
        dist must be -1 everywhere and is restored before returning.
        """
        n_t = len(nodes)
        for j in range(n_t):
            is_t[nodes[j]] = True
        for i in range(n_t):
            src = nodes[i]
            head = 0
            tail = 1
            dist[src] = 0
            queue[0] = src
            found = 1
            while head < tail and found < n_t:
                u = queue[head]
                head += 1
                du = dist[u]
                for k in range(ptr[u], ptr[u + 1]):
                    v = idx[k]
                    if dist[v] < 0:
                        dist[v] = du + 1
                        queue[tail] = v
                        tail += 1
                        if is_t[v]:
                            found += 1
            for j in range(n_t):
                d = dist[nodes[j]]
                out[i * n_t + j] = UNREACHABLE if d < 0 or d >= UNREACHABLE else d
            for j in range(tail):
                dist[queue[j]] = -1
        for j in range(n_t):
            is_t[nodes[j]] = False

    @nb.njit(parallel=True, cache=True)
    def _all_trips(ptr, idx, node_off, nodes, dist_off, out, n_chunks):
        n = len(ptr) - 1
        rows = len(node_off) - 1
        for c in nb.prange(n_chunks):
            dist = np.full(n, -1, np.int32)
            queue = np.empty(n, np.int32)
            is_t = np.zeros(n, np.bool_)
            for r in range(c, rows, n_chunks):
                a = node_off[r]
                b = node_off[r + 1]
                _trip_block(ptr, idx, nodes[a:b], out[dist_off[r]:dist_off[r + 1]],
                            dist, queue, is_t)


# ---------------------------------------------------------------- graph helpers
def csr_from_pairs(u, v, n_nodes):
    """Undirected CSR (int64 ptr, int32 idx) without self loops / duplicates."""
    u = np.asarray(u, np.int64)
    v = np.asarray(v, np.int64)
    keep = u != v
    src = np.concatenate([u[keep], v[keep]])
    dst = np.concatenate([v[keep], u[keep]])
    key = np.unique(src * n_nodes + dst)
    src = key // n_nodes
    dst = key % n_nodes
    ptr = np.zeros(n_nodes + 1, np.int64)
    np.add.at(ptr, src + 1, 1)
    np.cumsum(ptr, out=ptr)
    return ptr, dst.astype(np.int32)


def csr_from_edge_list(path):
    """CSR over the 0-based ids of SubGNN's ``edge_list.txt``."""
    pairs = np.loadtxt(path, dtype=np.int64, ndmin=2)
    n_nodes = int(pairs.max()) + 1
    present = np.zeros(n_nodes, bool)
    present[pairs.ravel()] = True
    if not present.all():
        raise ValueError(f"{path}: node ids are not contiguous 0..{n_nodes - 1}")
    ptr, idx = csr_from_pairs(pairs[:, 0], pairs[:, 1], n_nodes)
    return ptr, idx, n_nodes


def csr_from_networkx(graph, n_nodes, shift=1):
    edges = np.fromiter((node for edge in graph.edges() for node in edge), dtype=np.int64,
                        count=2 * graph.number_of_edges()).reshape(-1, 2) - shift
    if len(edges) and (edges.min() < 0 or edges.max() >= n_nodes):
        raise ValueError("graph labels must be contiguous 1..N")
    return csr_from_pairs(edges[:, 0], edges[:, 1], n_nodes)


# ---------------------------------------------------------------- trip table
def trip_node_sets(subgraphs_path):
    """Distinct sorted 0-based node ids of every subgraph row, in file order."""
    from .alignment import parse_subgraph_lines
    return [np.unique(np.asarray(r.nodes, np.int64)).astype(np.int32)
            for r in parse_subgraph_lines(subgraphs_path)]


def compute_trip_distances(ptr, idx, node_sets, threads=None):
    if nb is None:
        raise ImportError("numba is required to compute trip distances")
    sizes = np.asarray([len(s) for s in node_sets], np.int64)
    node_off = np.zeros(len(sizes) + 1, np.int64)
    np.cumsum(sizes, out=node_off[1:])
    dist_off = np.zeros(len(sizes) + 1, np.int64)
    np.cumsum(sizes * sizes, out=dist_off[1:])
    nodes = (np.concatenate(node_sets) if node_sets else np.zeros(0, np.int32)).astype(np.int32)
    out = np.empty(int(dist_off[-1]), np.uint16)
    if threads:
        nb.set_num_threads(int(threads))
    chunks = max(1, nb.get_num_threads() * 4)
    _all_trips(ptr, idx, node_off, nodes, dist_off, out, chunks)
    return node_off, nodes, dist_off, out


def build_trip_table(graph_dir, out_path=None, threads=None, log=print):
    graph_dir = Path(graph_dir)
    out_path = Path(out_path or graph_dir / "trip_distances.npz")
    t0 = time.monotonic()
    ptr, idx, n_nodes = csr_from_edge_list(graph_dir / "edge_list.txt")
    sets = trip_node_sets(graph_dir / "subgraphs.pth")
    log(f"[trip-distances] graph {n_nodes} nodes / {len(idx) // 2} edges, {len(sets)} subgraphs")
    node_off, nodes, dist_off, dist = compute_trip_distances(ptr, idx, sets, threads)
    unreachable = int((dist == UNREACHABLE).sum())
    meta = dict(format=FORMAT, version=VERSION, n_nodes=n_nodes, n_rows=len(sets),
                pairs=int(len(dist)), unreachable_pairs=unreachable,
                max_distance=int(dist[dist != UNREACHABLE].max()) if len(dist) else 0,
                seconds=round(time.monotonic() - t0, 1))
    tmp = out_path.with_name(out_path.name + ".building.npz")
    np.savez(tmp, node_off=node_off, nodes=nodes, dist_off=dist_off, dist=dist,
             meta=np.asarray(json.dumps(meta)))
    os.replace(tmp, out_path)
    log(f"[trip-distances] {meta} -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


def _key_hash(key):
    import hashlib
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little", signed=True)


class RowIndex:
    """Row of the first trip whose node set equals ``key`` (bytes of int32 nodes).

    Same answer as ``dict.setdefault(key, row)`` over the rows in order, but kept
    in numpy arrays: forked DataLoader workers read a dict of ~10^6 bytes keys by
    bumping their reference counts and so copy those pages into every worker
    (Harbin: hundreds of MB per worker).  Arrays are only read.
    """

    def __init__(self, nodes, node_off):
        self.nodes, self.node_off = nodes, node_off
        n = len(node_off) - 1
        h = np.fromiter((_key_hash(nodes[node_off[r]:node_off[r + 1]].tobytes()) for r in range(n)),
                        dtype=np.int64, count=n)
        self.order = np.argsort(h, kind="stable")  # equal hashes keep row order
        self.sorted_hash = h[self.order]

    def __len__(self):
        return len(self.order)

    def get(self, key, default=None):
        hk = _key_hash(key)
        lo = int(np.searchsorted(self.sorted_hash, hk, "left"))
        hi = int(np.searchsorted(self.sorted_hash, hk, "right"))
        for r in self.order[lo:hi].tolist():
            if self.nodes[self.node_off[r]:self.node_off[r + 1]].tobytes() == key:
                return r
        return default


class TripTable:
    def __init__(self, path):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        if self.meta.get("format") != FORMAT:
            raise ValueError(f"{path}: not a trip-distance table")
        self.node_off = z["node_off"]
        self.nodes = z["nodes"]
        self.dist_off = z["dist_off"]
        self.dist = z["dist"]
        self.index = RowIndex(self.nodes, self.node_off)

    def matrix(self, row):
        n = int(self.node_off[row + 1] - self.node_off[row])
        return self.dist[self.dist_off[row]:self.dist_off[row + 1]].reshape(n, n)

    @property
    def nbytes(self):
        return self.node_off.nbytes + self.nodes.nbytes + self.dist_off.nbytes + self.dist.nbytes


# ---------------------------------------------------------------- oracle
from .distances import DistanceOracle  # noqa: E402


class AnchorOracle(DistanceOracle):
    """Distance oracle for ``shortest_paths_mode=anchors``.

    Not a ``min_distance`` oracle: the dataset asks for ``sample_sims`` and gets
    only the entries SubGNN can index.
    """
    sparse = True

    def __init__(self, graph_dir, graph, n_nodes):
        self.graph_dir = Path(graph_dir)
        self.n_nodes = int(n_nodes)
        self.ptr, self.idx = csr_from_networkx(graph, self.n_nodes, shift=1)
        path = self.graph_dir / "trip_distances.npz"
        if not path.is_file():
            build_trip_table(self.graph_dir, path)
        self.table = TripTable(path)
        if self.table.meta["n_nodes"] != self.n_nodes:
            raise ValueError(f"{path}: built for {self.table.meta['n_nodes']} nodes, "
                             f"graph has {self.n_nodes}")
        self.landmarks = np.zeros(0, np.int64)
        self.landmark_dist = np.zeros((0, self.n_nodes), np.uint16)
        self.misses = 0
        self._scratch = None

    def set_landmarks(self, labels_one_based):
        nodes = np.unique(np.asarray(labels_one_based, np.int64).ravel()) - 1
        if len(nodes) and (nodes.min() < 0 or nodes.max() >= self.n_nodes):
            raise ValueError("landmark outside the graph")
        if np.array_equal(nodes, self.landmarks):
            return
        t0 = time.monotonic()
        table = np.empty((len(nodes), self.n_nodes), np.uint16)
        for i, s in enumerate(nodes):
            _bfs_full(self.ptr, self.idx, int(s), table[i])
        self.landmarks, self.landmark_dist = nodes, table
        print(f"[anchors] {len(nodes)} global anchors: BFS table {table.nbytes / 1e6:.1f} MB "
              f"in {time.monotonic() - t0:.1f}s", flush=True)

    def _trip_matrix(self, nodes0):
        row = self.table.index.get(nodes0.astype(np.int32).tobytes())
        if row is not None:
            return self.table.matrix(row)
        self.misses += 1
        if self._scratch is None or self._scratch[0].shape[0] != self.n_nodes:
            self._scratch = (np.full(self.n_nodes, -1, np.int32), np.empty(self.n_nodes, np.int32),
                             np.zeros(self.n_nodes, np.bool_))
        out = np.empty(len(nodes0) * len(nodes0), np.uint16)
        _trip_block(self.ptr, self.idx, nodes0.astype(np.int32), out, *self._scratch)
        return out.reshape(len(nodes0), len(nodes0))

    def sample_sims(self, subgraph_nodes, cc_ids, border, pad_value=0):
        """Similarities for one subgraph: keys (K,) 0-based node ids, vals (C, K)."""
        trip = np.unique(np.asarray(subgraph_nodes, np.int64) - 1)
        P = self._trip_matrix(trip)
        cc = np.asarray(cc_ids, np.int64)
        C = cc.shape[0]
        bd = np.asarray(border, np.int64) if border is not None else np.zeros((C, 0), np.int64)
        lm, LD = self.landmarks, self.landmark_dist
        keys = np.unique(np.concatenate([trip, bd[bd != pad_value] - 1, lm]))
        K = len(keys)
        pos_trip = np.searchsorted(keys, trip)
        pos_lm = np.searchsorted(keys, lm)
        D = np.full((C, K), np.inf, np.float64)
        valid = cc[:, 0] != pad_value
        for c in np.flatnonzero(valid):
            comp = cc[c][cc[c] != pad_value] - 1
            row = D[c]
            row[pos_trip] = P[np.searchsorted(trip, comp)].min(0)
            if len(lm):
                d_lm = LD[:, comp].min(1).astype(np.float64)
                row[pos_lm] = np.minimum(row[pos_lm], d_lm)
            b = bd[c][bd[c] != pad_value] - 1
            if len(b):
                pb = np.searchsorted(keys, b)
                row[pb] = np.minimum(row[pb], 1.0)
            rest = ~np.isfinite(row)
            if rest.any():
                # never indexed by SubGNN (another component's border): landmark bound
                if len(lm):
                    row[rest] = (d_lm[:, None] + LD[:, keys[rest]]).min(0)
                else:
                    row[rest] = UNREACHABLE
        D[D >= UNREACHABLE] = UNREACHABLE
        vals = (1.0 / (D.astype(np.float32) + 1.0)).astype(np.float32)
        vals[~valid] = pad_value
        return SampleSims(keys, vals, self.n_nodes)

    def min_distance(self, nodes0):
        raise RuntimeError("shortest_paths_mode=anchors has no dense rows; "
                           "SubgraphDataset must call sample_sims")

    def describe(self):
        return (f"anchors: exact trip-pair table {self.table.meta['n_rows']} subgraphs, "
                f"{self.table.nbytes / 1e6:.1f} MB; graph CSR {self.n_nodes} nodes "
                f"({(self.ptr.nbytes + self.idx.nbytes) / 1e6:.1f} MB); no N-wide rows")


# ---------------------------------------------------------------- batch objects
class SampleSims:
    __slots__ = ("keys", "vals", "n_nodes", "idx", "anchors")

    def __init__(self, keys, vals, n_nodes, idx=None, anchors=None):
        self.keys = keys
        self.vals = vals
        self.n_nodes = int(n_nodes)
        self.idx = idx            # позиция поездки в сплите (subgraph_idx)
        self.anchors = anchors    # {(атрибут, слой): строка якорей} из воркера


class LazySims:
    """Stands in for the dense (batch, components, N) NP_sim tensor."""

    def __init__(self, keys, vals, n_nodes, idx=None, anchors=None):
        self.keys = keys            # (B, K) int64, sorted per row, padded with n_nodes
        self.vals = vals            # (B, C, K) float32
        self.n_nodes = int(n_nodes)
        self.idx = idx              # list[int] | None
        self.anchors = anchors      # {(attr, layer): (B, ...) LongTensor} | None
        self._flat = None

    @classmethod
    def collate(cls, items, n_nodes):
        import torch
        B = len(items)
        C = items[0].vals.shape[0]
        K = max(len(it.keys) for it in items)
        keys = torch.full((B, K), int(n_nodes), dtype=torch.long)
        vals = torch.zeros((B, C, K), dtype=torch.float32)
        for b, it in enumerate(items):
            k = len(it.keys)
            keys[b, :k] = torch.from_numpy(np.asarray(it.keys, np.int64))
            vals[b, :, :k] = torch.from_numpy(it.vals)
        idx = anchors = None
        if items[0].anchors:
            idx = [int(it.idx) for it in items]
            anchors = {k: torch.stack([it.anchors[k] for it in items]) for k in items[0].anchors}
        return cls(keys, vals, n_nodes, idx, anchors)

    @property
    def shape(self):
        import torch
        B, C, _ = self.vals.shape
        return torch.Size((B, C, self.n_nodes))

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def to(self, device, non_blocking=False):
        return LazySims(self.keys.to(device, non_blocking=non_blocking),
                        self.vals.to(device, non_blocking=non_blocking), self.n_nodes,
                        self.idx, self.anchors)

    def pin_memory(self):
        return LazySims(self.keys.pin_memory(), self.vals.pin_memory(), self.n_nodes,
                        self.idx, self.anchors)

    def view(self, *shape):
        B, C, _ = self.vals.shape
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if tuple(int(s) for s in shape) != (B * C, self.n_nodes):
            raise ValueError(f"LazySims supports only view({B * C}, {self.n_nodes}), got {shape}")
        return _FlatSims(self)

    def dense(self):
        import torch
        B, C, K = self.vals.shape
        out = torch.zeros((B, C, self.n_nodes + 1), dtype=self.vals.dtype, device=self.vals.device)
        out.scatter_(2, self.keys[:, None, :].expand(B, C, K), self.vals)
        return out[:, :, :self.n_nodes]


class _FlatSims:
    def __init__(self, parent):
        self.p = parent

    def __getitem__(self, index):
        import torch
        rows, cols = index
        p = self.p
        B, C, K = p.vals.shape
        N1 = p.n_nodes + 1
        if p._flat is None:
            offs = torch.arange(B, device=p.keys.device, dtype=torch.long)[:, None] * N1
            p._flat = (p.keys + offs).reshape(-1)
        rows = torch.as_tensor(rows, device=p.keys.device).long().reshape(-1)
        cols = torch.as_tensor(cols, device=p.keys.device).long().reshape(-1)
        b = torch.div(rows, C, rounding_mode="floor")
        c = rows - b * C
        q = b * N1 + cols
        pos = torch.searchsorted(p._flat, q).clamp_(max=p._flat.numel() - 1)
        hit = (p._flat[pos] == q) & (cols >= 0) & (cols < p.n_nodes)
        k = (pos - b * K).clamp_(0, K - 1)
        out = p.vals[b, c, k]
        return torch.where(hit, out, torch.zeros_like(out))


def register_landmarks(subgnn):
    """Give the anchors oracle SubGNN's global position anchors (no-op otherwise)."""
    oracle = getattr(subgnn, "shortest_paths", None)
    if not getattr(oracle, "sparse", False):
        return
    ext = getattr(subgnn, "anchors_pos_ext", None) or {}
    labels = [np.asarray(v.detach().cpu() if hasattr(v, "detach") else v).ravel()
              for v in ext.values()]
    oracle.set_landmarks(np.concatenate(labels) if labels else np.zeros(0, np.int64))


def push_batch_anchors(subgnn, split, sims):
    """Якоря, посчитанные воркерами DataLoader, отдаются ленивым таблицам SubGNN на этот батч."""
    if not isinstance(sims, LazySims) or not sims.anchors:
        return
    for (attr, layer), rows in sims.anchors.items():
        table = (getattr(subgnn, attr, None) or {}).get(split, {}).get(layer)
        if table is not None and hasattr(table, 'set_batch'):
            table.set_batch(sims.idx, rows)
