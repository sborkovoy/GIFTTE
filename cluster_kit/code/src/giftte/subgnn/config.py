"""
src/giftte/subgnn/config.py
===========================
Глобальные настройки, которые код SubGNN читает как ``config.X``.
"""

from pathlib import Path

# Узлы графа нумеруются с 1, 0 — паддинг. Значение из upstream SubGNN.
PAD_VALUE = 0

# Корень с графовыми артефактами города; выставляется set_project_root().
PROJECT_ROOT = Path(".")


def set_project_root(path) -> Path:
    """Задаёт корень данных для всего вендоренного кода SubGNN."""
    global PROJECT_ROOT
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(
            f"dataset.graph_dir указывает на несуществующий каталог: {root}"
        )
    PROJECT_ROOT = root
    return PROJECT_ROOT
