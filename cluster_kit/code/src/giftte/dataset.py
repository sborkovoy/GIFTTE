"""Collation of SubGNN graph tensors and the associated trip data."""
from __future__ import annotations


import torch

from .subgnn.config import PAD_VALUE as DEFAULT_PAD_VALUE


def _lazy_n_nodes(batch):
    n = batch[0].get("n_nodes")
    if n is None:
        raise ValueError("anchors mode: item must carry n_nodes")
    return int(n)


def giftte_collate(batch, pad_value: int = DEFAULT_PAD_VALUE):
    """Коллация GIFTTEDataset.

    ``pad_value`` передаётся аргументом (через ``functools.partial``), а не
    читается из глобального модуля ``config``: так коллация работает и в
    форк-воркерах DataLoader, не завися от порядка импортов.
    """
    subgraph_ids_pad = torch.nn.utils.rnn.pad_sequence(
        [item["subgraph_ids"] for item in batch], batch_first=True, padding_value=pad_value
    )

    def _stack_optional(key):
        values = [item[key] for item in batch]
        if values[0] is None:
            return None
        if not isinstance(values[0], torch.Tensor):
            # shortest_paths_mode=anchors: разреженные сходства -> LazySims
            from .anchor_sims import LazySims
            return LazySims.collate(values, n_nodes=getattr(values[0], "n_nodes", None)
                                    or _lazy_n_nodes(batch))
        return torch.stack(values)

    cc_list = [item["cc_ids"] for item in batch]
    width = max(c.shape[-1] for c in cc_list)
    if any(c.shape[-1] != width for c in cc_list):
        # ленивые таблицы SubGNN: длина компонент своя у каждой поездки
        cc_list = [torch.nn.functional.pad(c, (0, width - c.shape[-1]), value=pad_value) for c in cc_list]
    cc_ids_stack = torch.stack(cc_list)
    B, max_n_cc, _ = cc_ids_stack.shape
    cc_ids_reshaped = cc_ids_stack.view(B * max_n_cc, -1)
    keep_cc = (torch.sum(torch.abs(cc_ids_reshaped), dim=0) != 0)
    cc_ids_trimmed = cc_ids_reshaped[:, keep_cc].view(B, max_n_cc, -1)

    # N_border в батч не кладём: SubGNN.encode_subgraph его не принимает и берёт
    # границы компонент из собственных self.{train,val,test}_N_border.
    graph_batch = {
        "subgraph_ids": subgraph_ids_pad,
        "cc_ids": cc_ids_trimmed,
        "NP_sim": _stack_optional("NP_sim"),
        "I_S_sim": _stack_optional("I_S_sim"),
        "B_S_sim": _stack_optional("B_S_sim"),
        "subgraph_idx": torch.stack([item["subgraph_idx"] for item in batch]),
    }

    out = {
        "graph": graph_batch,
        "y_log": torch.stack([item["y_log"] for item in batch]),
        "y_sec": torch.stack([item["y_sec"] for item in batch]),
    }

    # В графовом режиме тайловых полей в элементах просто нет.
    if "seq" not in batch[0]:
        return out

    seq_list = [item["seq"] for item in batch]
    max_len = max(s.shape[0] for s in seq_list)
    feat_dim = seq_list[0].shape[1]
    padded_seq = torch.zeros(len(seq_list), max_len, feat_dim, dtype=torch.float32)
    for i, s in enumerate(seq_list):
        if s.shape[0] > 0:
            padded_seq[i, :s.shape[0], :] = s

    out["seq"] = padded_seq
    out["lengths"] = torch.stack([item["lengths"] for item in batch])
    out["trip_features"] = torch.stack([item["trip_features"] for item in batch])
    return out
