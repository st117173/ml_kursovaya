"""Устойчивость к отбору кривых и инициализации сети при фиксированных настройках."""

import os
from ast import literal_eval
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from .analysis import read
from .data import CUTS, OUT, load_data, save
from .models import SEEDS, N, folds, forecast, prepare


def trial(args):
    batch, cut, chosen, peaks, method, mode, seeds = args
    pred = np.empty_like(batch.truth[:, :N])
    with threadpool_limits(limits=1):
        for train, test in folds(batch):
            group = batch.groups[test[0]]
            if mode == "eligible":
                train = np.flatnonzero(batch.groups != group)
            pred[test] = forecast(
                batch,
                train,
                test,
                "Last",
                method,
                chosen[group, cut, method],
                seeds,
                validation=True,
            )
    mae = np.abs(pred - batch.truth[:, :N]).mean(axis=1)
    rows = []
    for testing, mask in [("paired", batch.paired), ("all", np.ones(len(mae), dtype=bool))]:
        hits = int((mae[mask] <= 0.05 * peaks[mask]).sum())
        rows.append(
            {
                "cut": cut,
                "model": method,
                "training": mode,
                "testing": testing,
                "count": mask.sum(),
                "hits": hits,
                "pct": 100 * hits / mask.sum(),
                "mae": mae[mask].mean(),
            }
        )
    return rows, pred


def sensitivity():
    curves, _ = load_data()
    chosen = {
        (r["source"], int(r["cut"]), r["model"]): literal_eval(r["parameters"])
        for r in read("tuning.csv")
        if r["chosen"] == "True"
    }
    rows = []
    with ProcessPoolExecutor(max_workers=int(os.getenv("TENSILE_JOBS", "6"))) as pool:
        for cut in CUTS:
            used = [c for c in curves if c.end > cut / 100]
            batch, _ = prepare(used, cut, direct_only=True)
            peaks = np.array([c.stress[c.peak] for c in used])
            tasks = [
                (method, mode, SEEDS)
                for method in ("KRR", "MLP")
                for mode in ("original", "eligible")
            ]
            if cut <= 3:
                tasks.extend(
                    ("MLP", f"seeds_{i}", tuple(range(i, i + 3))) for i in range(81, 111, 3)
                )
            args = [(batch, cut, chosen, peaks, *task) for task in tasks]
            forecasts = {}
            for results, pred in pool.map(trial, args):
                rows.extend(results)
                method, mode = results[0]["model"], results[0]["training"]
                if mode == "original":
                    with np.load(OUT / f"forecast_{cut}.npz") as saved:
                        idx = np.isin([c.name for c in used], saved["names"])
                        np.testing.assert_array_equal(
                            np.array([c.name for c in used])[idx], saved["names"]
                        )
                        np.testing.assert_allclose(pred[idx], saved[method], atol=1e-6, rtol=0)
                forecasts[method + "_" + mode] = pred
            np.savez_compressed(
                OUT / f"sensitivity_{cut}.npz",
                names=[c.name for c in used],
                stress=batch.truth[:, :N],
                strain=batch.query[:, :N],
                **forecasts,
            )
            print(f"Проверена устойчивость при {cut}%", flush=True)
    save("population.csv", rows)
