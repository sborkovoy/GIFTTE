"""Память: учёт пиков и отказ от неиспользуемых таблиц SubGNN.

SubGNN при ``trainable_cc=False`` всё равно строит таблицы эмбеддингов компонент
для train/val/test: ``initialize_cc_embeddings(весь сплит)`` разом кладёт на GPU
тензор (поездки x 25 x длина компоненты x 64) — 3–7 ГБ на Риме/Абакане — и шесть
копий таблиц.  ``encode_subgraph`` в этом режиме их не читает: эмбеддинги
компонент считаются по батчу.  Здесь у экземпляра (код SubGNN не меняется)
подменяется только построение этих таблиц: вместо них крошечные заглушки.
"""
from __future__ import annotations

import types

import numpy as np

CHANNELS = ('N_I', 'N_B', 'S_I', 'S_B', 'P_I', 'P_B')
SPLITS = {'all': ('train', 'val', 'test'), 'train_val': ('train', 'val'),
          'train': ('train',), 'val': ('val',), 'test': ('test',)}


def _stub_init_all_embeddings(self, split='all', trainable=False):
    import torch
    if trainable:
        raise RuntimeError('stub CC tables are only valid with trainable_cc=False')
    stub = torch.zeros((1, 1, int(self._hparams['node_embed_size'])), device=self._device)
    for name in SPLITS[split]:
        if name == 'train':
            for ch in CHANNELS:
                setattr(self, f'train_{ch}_cc_embed', stub)
        else:
            self._register_channel_buffers(name, stub)


def skip_unused_cc_tables(sg):
    if sg._hparams.get('trainable_cc'):
        return False
    sg.init_all_embeddings = types.MethodType(_stub_init_all_embeddings, sg)
    return True


def mem_stats(device=None):
    """Пики памяти процесса и GPU (МБ)."""
    out = {}
    try:
        import torch
        if torch.cuda.is_available():
            out['gpu_peak_alloc_mb'] = round(torch.cuda.max_memory_allocated() / 2**20)
            out['gpu_peak_reserved_mb'] = round(torch.cuda.max_memory_reserved() / 2**20)
    except Exception:
        pass
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith(('VmHWM', 'VmRSS')):
                    k, v = line.split(':')
                    out[{'VmHWM': 'rss_peak_mb', 'VmRSS': 'rss_mb'}[k]] = round(int(v.split()[0]) / 1024)
        with open('/proc/meminfo') as f:
            info = {l.split(':')[0]: int(l.split()[1]) for l in f}
        out['host_used_mb'] = round((info['MemTotal'] - info['MemAvailable']) / 1024)
        out['host_total_mb'] = round(info['MemTotal'] / 1024)
    except OSError:
        pass
    out.update({k: v for k, v in _PEAK.items() if v})
    return out


_PEAK = {'host_peak_mb': 0, 'tree_peak_mb': 0}


def _tree_rss_mb(root_pid):
    import os
    total = 0
    try:
        pids = [p for p in os.listdir('/proc') if p.isdigit()]
    except OSError:
        return 0
    for p in pids:
        try:
            with open(f'/proc/{p}/status') as f:
                st = dict(line.split(':', 1) for line in f if ':' in line)
            if int(p) == root_pid or int(st.get('PPid', '0').strip()) == root_pid:
                total += int(st.get('VmRSS', '0 kB').split()[0])
        except (OSError, ValueError):
            continue
    return round(total / 1024)


def start_host_monitor(interval=15.0):
    """Фоновый замер: пик занятой RAM машины и пик RSS процесса вместе с воркерами."""
    import os, threading, time
    root = os.getpid()

    def loop():
        while True:
            try:
                with open('/proc/meminfo') as f:
                    info = {l.split(':')[0]: int(l.split()[1]) for l in f}
                _PEAK['host_peak_mb'] = max(_PEAK['host_peak_mb'],
                                            round((info['MemTotal'] - info['MemAvailable']) / 1024))
                _PEAK['tree_peak_mb'] = max(_PEAK['tree_peak_mb'], _tree_rss_mb(root))
            except OSError:
                return
            time.sleep(interval)
    threading.Thread(target=loop, daemon=True).start()


def freeze_for_workers():
    """gc.freeze перед fork воркеров DataLoader: сборщик мусора не трогает унаследованные
    объекты (граф networkx, списки подграфов), и страницы не копируются в каждый воркер."""
    import gc
    gc.collect()
    gc.freeze()


class CompactMatches:
    """Список кортежей (graph_index:int, trip_row:int, trip_id:str) в numpy-столбцах.

    __getitem__ возвращает тот же кортеж Python-значений. Список из ~10^6 кортежей
    воркеры DataLoader копировали бы себе по мере чтения (счётчики ссылок).
    """

    def __init__(self, matches):
        self.g = np.fromiter((m[0] for m in matches), dtype=np.int64, count=len(matches))
        self.i = np.fromiter((m[1] for m in matches), dtype=np.int64, count=len(matches))
        self.t = np.asarray([m[2] for m in matches], dtype=str)

    @staticmethod
    def fits(matches):
        return (isinstance(matches, list) and len(matches) > 0
                and all(type(m) is tuple and len(m) == 3 and type(m[0]) is int and type(m[1]) is int
                        and type(m[2]) is str for m in matches))

    def __len__(self):
        return len(self.g)

    def __getitem__(self, k):
        if isinstance(k, slice):
            return [self[j] for j in range(*k.indices(len(self)))]
        return int(self.g[k]), int(self.i[k]), str(self.t[k])

    def __iter__(self):
        for k in range(len(self)):
            yield self[k]


def compact_matches(ds):
    """Перед fork воркеров: ds.matches -> CompactMatches, если это список (int, int, str)."""
    m = getattr(ds, 'matches', None)
    if CompactMatches.fits(m):
        cm = CompactMatches(m)
        if len(cm) != len(m) or not all(a == b for a, b in zip(cm, m)):
            raise AssertionError('CompactMatches differs from the original matches')
        ds.matches = cm
        return True
    return False


class CSRList:
    """Список списков узлов (subgraph_list SubGNN) в двух numpy-массивах.

    __getitem__ возвращает тот же list[int], что и исходный список. Зачем: воркеры
    DataLoader (fork) при каждом чтении трогают счётчики ссылок Python-списков и
    копируют их страницы себе; у Харбина это ~0.8 ГБ на воркер. Массивы numpy
    при чтении не копируются.
    """

    def __init__(self, lists):
        import itertools
        n = len(lists)
        lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=n)
        self.ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(lens, out=self.ptr[1:])
        self.idx = np.fromiter(itertools.chain.from_iterable(lists), dtype=np.int64, count=int(self.ptr[-1]))

    def __len__(self):
        return len(self.ptr) - 1

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        import operator
        i = operator.index(i)
        n = len(self)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(i)
        return self.idx[self.ptr[i]:self.ptr[i + 1]].tolist()

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]
