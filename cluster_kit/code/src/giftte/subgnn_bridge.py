"""
src/giftte/subgnn_bridge.py
===========================
Подключение SubGNN к GIF-TTE.

SubGNN вендорён в :mod:`src.giftte.subgnn`.
Этот модуль остаётся единственной точкой, где GIF-TTE настраивает SubGNN: он
выставляет PROJECT_ROOT города и отдаёт класс энкодера.
"""

from __future__ import annotations

from typing import Optional, Tuple

from .subgnn import config as subgnn_config
from .subgnn import SubGNNEncoder

# Узлы нумеруются с 1, 0 — паддинг (значение из upstream SubGNN).
DEFAULT_PAD_VALUE = subgnn_config.PAD_VALUE


def bind_subgnn(project_root: Optional[str] = None) -> Tuple[type, object]:
    """Возвращает ``(класс энкодера, модуль config)`` с выставленным PROJECT_ROOT.

    ``project_root`` — каталог с графовыми артефактами города (edge_list.txt,
    subgraphs.pth, graphsaint_gcn_embeddings.pth, shortest_path_matrix.npy, ...).
    """
    if project_root is not None:
        subgnn_config.set_project_root(project_root)
    return SubGNNEncoder, subgnn_config


def pad_value(config_module: Optional[object] = None) -> int:
    if config_module is None:
        return DEFAULT_PAD_VALUE
    return int(getattr(config_module, "PAD_VALUE", DEFAULT_PAD_VALUE))
