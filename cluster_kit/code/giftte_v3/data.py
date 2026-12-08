"""Align prepared trip and map features to the graph split using trip IDs."""
from __future__ import annotations
import math
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class PreparedTrips:
    """Materialized compressed members shared by train/val/test datasets."""
    def __init__(self, path):
        with np.load(path) as trip_data:
            self.offsets = trip_data['offsets']
            self.step_features = trip_data['step_features']
            self.delta_time = trip_data['delta_time']
            self.trip_features = trip_data['trip_features']
            self.target_sec = trip_data['target_sec']
            self.trip_ids = trip_data['trip_ids']
            self.road_seq = trip_data['road_seq']


@lru_cache(maxsize=4)
def load_prepared_trips(path):
    return PreparedTrips(str(Path(path).expanduser().resolve()))

class AlignedSubGNNTrips(Dataset):
    def __init__(self, graph_dataset, subgraph_rows, prepared_trips, visual_npy,
                 split, max_len=192, use_map=True):
        self.graph_ds = graph_dataset
        self.use_map = use_map
        # trips.npz сжат. Обращение NpzFile['name'] распаковывает member заново,
        # поэтому материализуем используемые массивы один раз при создании loader.
        # На Linux worker-процессы наследуют эти read-only страницы через fork/COW.
        trip_data = load_prepared_trips(str(Path(prepared_trips).expanduser().resolve()))
        self.offsets = trip_data.offsets
        self.step_features = trip_data.step_features
        self.delta_time = trip_data.delta_time
        self.trip_features = trip_data.trip_features
        self.target_sec = trip_data.target_sec
        self.road_seq = trip_data.road_seq
        trip_ids = trip_data.trip_ids.tolist()
        self.visual = np.load(visual_npy, mmap_mode='r')
        point_ids_path = visual_npy.with_name(visual_npy.stem + '_point_ids.npy')
        self.visual_point_ids=(np.load(point_ids_path,mmap_mode='r')
                               if self.use_map and point_ids_path.is_file() else None)
        self.max_len = int(max_len)
        if len(trip_ids) != len(set(trip_ids)):
            raise ValueError('Prepared trips contain duplicate trip_id values')
        by_id = {str(value): i for i, value in enumerate(trip_ids)}
        rows = [r for r in subgraph_rows if r.split == split]
        if graph_dataset is not None and len(rows) != len(graph_dataset):
            raise ValueError(f'SubGNN {split} graph dataset has {len(graph_dataset)} rows, '
                             f'but subgraphs.pth has {len(rows)}. Do not use train_subset_size.')
        n_points=int(self.offsets[-1])
        if self.use_map and self.visual_point_ids is None:
            if len(self.visual)!=n_points:
                raise ValueError('Dense visual.npy MUST match prepared global point offsets')
        elif self.use_map:
            if len(self.visual_point_ids)!=n_points:
                raise ValueError('visual point ids MUST match prepared global point offsets')
            if len(self.visual_point_ids) and int(self.visual_point_ids.max())>=len(self.visual):
                raise ValueError('visual point ids contain an out-of-range embedding id')
        self.matches = []
        missing = []
        for r in rows:
            if r.trip_id is None:
                raise ValueError('subgraphs.pth requires 4th trip_id column; positional alignment forbidden')
            i = by_id.get(str(r.trip_id))
            if i is None:
                missing.append(r.trip_id)
                continue
            if abs(float(r.label) - float(self.target_sec[i])) > 0.51:
                raise ValueError(f'Target mismatch trip {r.trip_id}: graph={r.label} '
                                 f'vs prepared={self.target_sec[i]}')
            self.matches.append((r.position_in_split, i, str(r.trip_id)))
        if missing:
            print(f'[align] {split}: {len(missing)} subgraphs missing prepared trip, '
                  f'first={missing[0]}', flush=True)
        if not self.matches: raise ValueError(f'No aligned trips for {split}')
        print(f'[align] {split}: {len(self.matches)} aligned trips', flush=True)

    def __len__(self): return len(self.matches)

    def __getitem__(self, index):
        graph_index, i, trip_id = self.matches[index]
        a, b = map(int, self.offsets[[i, i+1]])
        n = b - a
        if n < 1: raise ValueError(f'Trip {trip_id} has no points')
        needs_steps = self.graph_ds is not None or self.use_map
        if n > self.max_len:
            selected = np.unique(np.rint(np.linspace(0,n-1,self.max_len)).astype(np.int64))
            point_ids = a + selected
            dt = np.zeros(len(selected), dtype=np.float32)
            step = (self.step_features[point_ids].astype(np.float32).copy()
                    if needs_steps else None)
            for k in range(1,len(selected)):
                i0,i1 = int(selected[k-1]),int(selected[k])
                dt[k] = float(self.delta_time[a+i0+1:a+i1+1].sum())
                if step is not None:
                    segment_m = np.expm1(self.step_features[a+i0+1:a+i1+1,0]).sum()
                    step[k,0] = math.log1p(float(segment_m))
        else:
            point_ids = np.arange(a,b, dtype=np.int64)
            dt = self.delta_time[a:b].astype(np.float32)
            step = self.step_features[a:b].astype(np.float32) if needs_steps else None
        target = float(self.target_sec[i])
        item = dict(lengths=torch.tensor(len(point_ids), dtype=torch.long), delta_sec=torch.from_numpy(dt.copy()),
                    y_log=torch.tensor([math.log1p(target)], dtype=torch.float32),
                    y_sec=torch.tensor([target], dtype=torch.float32), trip_id=trip_id)
        trip = self.trip_features[i]
        if self.use_map:
            visual_ids = self.visual_point_ids[point_ids] if self.visual_point_ids is not None else point_ids
            item['seq'] = torch.tensor(self.visual[visual_ids], dtype=torch.float32)
            total = math.expm1(float(trip[0]))
            geometry = step[:, :4].copy()
            geometry[:, 0] = np.expm1(step[:, 0].astype(np.float64)) / (total if total > 0 else 1.)
            item['visual_steps'] = torch.from_numpy(geometry)
            item['visual_turns'] = torch.tensor(trip[4:6], dtype=torch.float32)
        if self.graph_ds is None:
            item['shared_features'] = torch.tensor(np.concatenate((trip[:1], trip[7:11])), dtype=torch.float32)
            return item
        nodes, cc_ids, _, sim, i_s_sim, b_s_sim, idx_tensor, _ = self.graph_ds[graph_index]
        road_steps = step[:, 4:]
        item.update(subgraph_ids=nodes, cc_ids=cc_ids, NP_sim=sim, I_S_sim=i_s_sim,
                    B_S_sim=b_s_sim, subgraph_idx=idx_tensor, step_features=torch.from_numpy(road_steps.copy()),
                    road_ids=torch.from_numpy(self.road_seq[point_ids].astype(np.int64)),
                    trip_features=torch.tensor(trip, dtype=torch.float32))
        return item


def _collate_visual_geometry(batch):
    return dict(visual_steps=pad_sequence([item['visual_steps'] for item in batch], batch_first=True),
                visual_turns=torch.stack([item['visual_turns'] for item in batch]))


def collate_exact(batch, pad_value=0, *, use_graph=True, use_map=True):
    if not use_graph:
        seq = pad_sequence([item['seq'] for item in batch], batch_first=True)
        out = dict(seq=seq, sequence_size=seq.size(1),
                   lengths=torch.stack([item['lengths'] for item in batch]),
                   shared_features=torch.stack([item['shared_features'] for item in batch]),
                   delta_sec=pad_sequence([item['delta_sec'] for item in batch], batch_first=True),
                   y_sec=torch.stack([item['y_sec'] for item in batch]),
                   trip_ids=[item['trip_id'] for item in batch])
        out.update(_collate_visual_geometry(batch))
        return out
    # Reuse the original GIFTTE graph collation: no reimplementation of
    # internal SubGNN's input contract.
    from src.giftte.dataset import giftte_collate
    output = giftte_collate(batch, pad_value=pad_value)
    if not use_map:
        output['lengths'] = torch.stack([item['lengths'] for item in batch])
        output['trip_features'] = torch.stack([item['trip_features'] for item in batch])
        B, L = len(batch), int(output['lengths'].max())
    else:
        B, L, _ = output['seq'].shape
    f = batch[0]['step_features'].size(-1)
    steps = torch.zeros(B,L,f,dtype=torch.float32)
    delta = torch.zeros(B,L,dtype=torch.float32)
    roads = torch.zeros(B,L,dtype=torch.long)
    for i,b in enumerate(batch):
        n = int(b['lengths'])
        steps[i,:n] = b['step_features']
        delta[i,:n] = b['delta_sec']
        roads[i,:n] = b['road_ids']
    output['delta_sec'] = delta
    output['trip_ids'] = [b['trip_id'] for b in batch]
    trip = output.pop('trip_features')
    output['shared_features'] = torch.cat((trip[:, :1], trip[:, 7:11]), dim=-1)
    output['sequence_size'] = L
    graph = output['graph']
    graph['road_ids'] = roads
    graph['step_features'] = steps
    graph['route_summary'] = trip[:, [1, 2, 3, 6]]
    if use_map:
        output.update(_collate_visual_geometry(batch))
    return output


def to_device(batch, device):
    if isinstance(batch,torch.Tensor): return batch.to(device, non_blocking=True)
    if type(batch).__name__=='LazySims': return batch.to(device, non_blocking=True)
    if isinstance(batch,dict): return {k:to_device(v,device) for k,v in batch.items()}
    return batch
