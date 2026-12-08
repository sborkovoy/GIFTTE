"""Load matching SubGNN subgraphs, trajectories and precomputed map features."""

from functools import partial

import torch
from torch.utils.data import DataLoader

from .data import AlignedSubGNNTrips, collate_exact


def make_loader(subgnn, graph_dir, prepared, visual, split, batch_size, max_len, workers,
                pad_value, shuffle, prefetch_factor=2, *, use_graph=True, use_map=True):
    from src.giftte.alignment import parse_subgraph_lines
    from src.giftte.subgraph_dataset import SubgraphDataset
    from src.giftte.anchor_sims import register_landmarks
    path=graph_dir/'subgraphs.pth'
    rows=parse_subgraph_lines(path)
    graph_ds = None
    if use_graph:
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
                         use_map=use_map)
    kwargs=dict(dataset=ds,batch_size=batch_size,shuffle=shuffle,
           collate_fn=partial(collate_exact, pad_value=pad_value, use_graph=use_graph, use_map=use_map),
           num_workers=workers,pin_memory=torch.cuda.is_available(),
           persistent_workers=bool(workers))
    if workers:
        kwargs['prefetch_factor']=int(prefetch_factor)
    return DataLoader(**kwargs)
