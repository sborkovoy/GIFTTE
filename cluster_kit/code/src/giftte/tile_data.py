"""
src/giftte/tile_data.py
=======================
Тайловая ветка GIF-TTE: чтение предвычисленных .npz и сжатие последовательностей.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# Порядок базовых признаков в матрице тайлов — совпадает с vec_npz.SELECTED_BASE_FEATURES,
# от него зависит выбор «важных» тайлов в compress_sequence.
SELECTED_BASE_FEATURES = [
    "dir_x",
    "dir_y",
    "step_l1_log",
    "step_euclid_log",
    "repeated",
    "turn_cos",
    "turn_sin",
    "is_sharp_turn",
    "progress_idx",
    "remaining_idx",
    "progress_l1",
    "remaining_l1",
]
BASE_IDX = {name: i for i, name in enumerate(SELECTED_BASE_FEATURES)}

REQUIRED_INDEX_COLUMNS = ("file_name", "npz_path", "target_sec")


def compress_sequence(x: np.ndarray, max_seq_len: int) -> np.ndarray:
    """Сжимает последовательность тайлов до max_seq_len, сохраняя «важные» тайлы.

    Важность = длина шага + повороты + резкие повороты + повторные посещения.
    Первый и последний тайлы, а также равномерная сетка (35% бюджета) остаются
    всегда — остальное добирается по убыванию важности.
    """
    n = len(x)
    if n <= max_seq_len:
        return x.astype(np.float32, copy=False)
    if max_seq_len <= 2:
        idx = np.linspace(0, n - 1, max_seq_len, dtype=int)
        return x[idx].astype(np.float32)

    step = np.expm1(x[:, BASE_IDX["step_l1_log"]])
    turn = np.abs(x[:, BASE_IDX["turn_sin"]])
    sharp = x[:, BASE_IDX["is_sharp_turn"]]
    repeated = x[:, BASE_IDX["repeated"]]
    importance = 1.0 + step + 0.75 * turn + 0.75 * sharp + 0.35 * repeated

    fixed = {0, n - 1}
    uniform_budget = max(0, int(0.35 * max_seq_len))
    if uniform_budget > 0:
        uniform_idx = np.linspace(0, n - 1, uniform_budget, dtype=int)
        fixed.update(int(i) for i in uniform_idx)

    remaining_budget = max_seq_len - len(fixed)
    if remaining_budget > 0:
        for idx in np.argsort(-importance):
            if idx not in fixed:
                fixed.add(int(idx))
                if len(fixed) >= max_seq_len:
                    break

    selected = np.array(sorted(fixed))
    if len(selected) > max_seq_len:
        selected = selected[:max_seq_len]
    elif len(selected) < max_seq_len:
        fill = np.linspace(0, n - 1, max_seq_len, dtype=int)
        selected = np.unique(np.concatenate([selected, fill]))[:max_seq_len]

    return x[selected].astype(np.float32)


def iqr_bounds(targets: Sequence[float], multiplier: float = 1.5) -> Tuple[float, float]:
    """Границы отсева выбросов по межквартильному размаху.

        IQR   = q75 - q25
        lower = min(0, q25 - multiplier * IQR)
        upper = q75 + multiplier * IQR

    Нижняя граница зажата нулём сверху: отрицательное время поездки смысла не
    имеет, поэтому снизу мы по факту ничего не режем.
    """
    values = np.asarray(targets, dtype=np.float64)
    if values.size == 0:
        raise ValueError("iqr_bounds: пустая выборка target_sec")
    q25, q75 = np.percentile(values, [25.0, 75.0])
    iqr = q75 - q25
    lower = min(0.0, q25 - multiplier * iqr)
    upper = q75 + multiplier * iqr
    return float(lower), float(upper)


class PrecomputedTripDataset(Dataset):
    """Поездки из index.csv + предвычисленных .npz.

    Отдаёт сырую (не сжатую и не отскейленную) матрицу тайлов: сжатие и скейлинг
    делает :class:`~src.giftte.dataset.GIFTTEDataset`, чтобы скейлеры обучались
    строго на train-сплите.
    """

    def __init__(self, index_csv: str, max_target_sec: Optional[float] = None):
        self.index_csv = index_csv
        self.max_target_sec = max_target_sec

        df = pd.read_csv(index_csv).copy()
        missing = [c for c in REQUIRED_INDEX_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"{index_csv}: не хватает колонок {missing}")

        df = df.dropna(subset=list(REQUIRED_INDEX_COLUMNS)).reset_index(drop=True)
        df["file_name"] = df["file_name"].astype(str)
        df["npz_path"] = df["npz_path"].astype(str)
        df["target_sec"] = df["target_sec"].astype(np.float32)

        index_dir = Path(index_csv).resolve().parent
        df["npz_path"] = df["npz_path"].map(
            lambda p: p if os.path.isabs(p) else str((index_dir / p).resolve())
        )

        # По умолчанию None — датасет ничего не режет. Отсев выбросов делает движок
        # по IQR, посчитанному на train-сплите.
        if max_target_sec is not None:
            df = df[df["target_sec"] < float(max_target_sec)].reset_index(drop=True)

        missing_files = [p for p in df["npz_path"].tolist() if not os.path.exists(p)]
        if missing_files:
            raise FileNotFoundError(
                f"Не найдены .npz ({len(missing_files)} шт). Первый: {missing_files[0]}"
            )

        self.df = df
        self.items = list(zip(
            df["file_name"].tolist(),
            df["npz_path"].tolist(),
            df["target_sec"].tolist(),
        ))

    @property
    def file_names(self) -> List[str]:
        """Ключ для стыковки с графовой веткой."""
        return [item[0] for item in self.items]

    @property
    def targets_sec(self) -> np.ndarray:
        return np.asarray([item[2] for item in self.items], dtype=np.float64)

    def raw_arrays(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Сырые (tile_features, trip_features) без создания тензоров.

        Используется при обучении скейлеров: так они не платят за конвертацию в
        torch и за создание словаря на каждую поездку.
        """
        _file_name, npz_path, _target = self.items[idx]
        with np.load(npz_path) as data:
            return (data["tile_features"].astype(np.float32),
                    data["trip_features"].astype(np.float32))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        file_name, _npz_path, target_sec = self.items[idx]
        x, trip_features = self.raw_arrays(idx)
        y_sec = float(target_sec)
        return {
            "x": torch.from_numpy(x),
            "length": torch.tensor(len(x), dtype=torch.long),
            "trip_features": torch.from_numpy(trip_features),
            "y": torch.tensor([np.log1p(y_sec)], dtype=torch.float32),
            "y_sec": torch.tensor([y_sec], dtype=torch.float32),
            "name": file_name,
        }
