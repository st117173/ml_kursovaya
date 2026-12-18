"""Исходные испытания и доступная к моменту остановки часть записи."""

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
KSI = 6.89476
CUTS = (2, 3, 4, 5)
SEED = 117173


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class Curve:
    name: str
    source: str
    strain: np.ndarray
    stress: np.ndarray
    peak: int

    @property
    def end(self):
        return self.strain[self.peak]

    @property
    def terminal(self):
        return self.peak == len(self.stress) - 1

    def truth(self, grid):
        # Сохраняем первое достижение каждой деформации и сам пик.
        e, s = loading(self.strain[: self.peak], self.stress[: self.peak])
        mask = e < self.end
        return np.interp(grid, np.r_[e[mask], self.end], np.r_[s[mask], self.stress[self.peak]])


def loading(e, s):
    keep = (e > 0) & (e > np.maximum.accumulate(np.r_[0, e[:-1]]))
    return np.r_[0, e[keep]], np.r_[0, s[keep]]


def observe(strain, stress, cut):
    """Остановиться перед первым превышением порога, даже если позже была разгрузка."""
    beyond = np.flatnonzero(strain > cut / 100)
    stop = int(beyond[0]) if beyond.size else len(strain)
    return loading(strain[:stop], stress[:stop])


def load_data():
    digest, path = (ROOT / "data/SHA256SUMS").read_text().split()
    data = ROOT / path
    if hashlib.sha256(data.read_bytes()).hexdigest() != digest:
        raise ValueError("Неверная контрольная сумма all-data.mat")
    seen, curves, audit = {}, [], []
    for row in loadmat(data, simplify_cells=True)["data"]:
        raw = row["engCurve"]
        if raw.shape[1] != 2 or not np.isfinite(raw).all():
            raise ValueError(row["name"])
        e, s = raw.T
        i = int(s.argmax())
        c = Curve(row["name"], row["dataSrc"], e, s * KSI, i)
        if not np.isclose(c.end, row["eu"], atol=1e-5) or not np.isclose(s[i], row["Fu"]):
            raise ValueError(f"Не совпадает максимум {c.name}")
        key = raw.tobytes()
        gap = np.diff(e[: i + 1]).max()
        if key in seen:
            status = "duplicate"
        elif c.end <= 0.02:
            status = "peak_by_2"
        elif gap > 0.02:
            status = "gap"
        else:
            status = "paired" if c.end > 0.05 else "early"
            curves.append(c)
        audit.append(
            {
                "sample": c.name,
                "source": c.source,
                "status": status,
                "copy_of": seen.get(key, ""),
                "peak_strain": c.end,
                "peak_mpa": c.stress[i],
                "terminal": c.terminal,
                "max_gap": gap,
                "reversals": sum(np.diff(e[: i + 1]) < 0),
                "grade": row["steelType"],
                "points": len(e),
            }
        )
        seen.setdefault(key, c.name)
    return curves, audit
