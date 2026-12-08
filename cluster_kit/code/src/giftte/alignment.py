"""Parse the subgraph file shared by the graph encoder and trip loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

SPLITS = ("train", "val", "test")


@dataclass
class SubgraphRow:
    nodes: List[int]
    label: float
    split: str
    position_in_split: int
    trip_id: Optional[str]


def parse_subgraph_lines(subgraphs_path) -> List[SubgraphRow]:
    """Единственный парсер ``subgraphs.pth`` в проекте.

    Формат строки: ``nodes \\t label \\t split[ \\t trip_id]``, где nodes — узлы через
    дефис, label — время поездки в секундах, split — train/val/test.

    Этим же парсером пользуется вендоренный ``subgraph_utils.read_subgraphs``:
    правила пропуска битых строк обязаны совпадать до строчки, иначе нумерация
    подграфов в SubGNN разъедется с нумерацией в стыковке.
    """
    path = Path(subgraphs_path)
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл подграфов: {path}")

    rows: List[SubgraphRow] = []
    counters = {split: 0 for split in SPLITS}
    with open(path) as fin:
        for line in fin:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            nodes = [int(n) for n in parts[0].split("-") if n != ""]
            if not nodes:
                continue
            split = parts[2].strip()
            if split not in counters:
                continue
            trip_id = parts[3].strip() if len(parts) > 3 and parts[3].strip() else None
            rows.append(SubgraphRow(nodes, float(parts[1]), split,
                                    counters[split], trip_id))
            counters[split] += 1
    if not rows:
        raise ValueError(f"{path}: не удалось прочитать ни одной строки подграфа")
    return rows
