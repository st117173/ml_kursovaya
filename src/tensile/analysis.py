"""Расчёты и парные сравнения на одинаковых образцах."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from .data import CUTS, OUT, SEED, load_data, save
from .laws import HS, LAWS, VARIANTS
from .models import CONFIG, N, evaluate, label, prepare


def measure(curves, cut, batch, predictions):
    rows = []
    for model, y in predictions.items():
        error = y - batch.truth
        for i, c in enumerate(curves):
            full, common = np.split(error[i], 2)
            mae = np.abs(full).mean()
            rows.append(
                {
                    "sample": c.name,
                    "source": c.source,
                    "model": model,
                    "cut": cut,
                    "terminal": c.terminal,
                    "paired": bool(batch.paired[i]),
                    "mae": mae,
                    "rmse": np.sqrt(np.mean(full**2)),
                    "peak_abs": abs(full[-1]),
                    "relative": 100 * mae / c.stress[c.peak],
                    "common": np.abs(common).mean() if batch.paired[i] else np.nan,
                }
            )
    return rows


def run():
    curves, audit = load_data()
    save("audit.csv", audit)
    rows, parameters, tuning = [], [], []
    with (
        threadpool_limits(limits=1),
        ProcessPoolExecutor(max_workers=int(os.getenv("TENSILE_JOBS", "6"))) as pool,
    ):
        for cut in CUTS:
            used = [c for c in curves if c.end > 0.05 or cut == 2]
            batch, fits = prepare(used, cut)
            pred, params = evaluate(batch, cut, pool)
            rows.extend(measure(used, cut, batch, pred))
            parameters.extend(fits)
            tuning.extend(params)
            np.savez_compressed(
                OUT / f"forecast_{cut}.npz",
                names=[c.name for c in used],
                strain=batch.query[:, :N],
                stress=batch.truth[:, :N],
                common_strain=batch.query[:, N:],
                common_stress=batch.truth[:, N:],
                **{"common_" + k: v[:, N:] for k, v in pred.items()},
                **{k: v[:, :N] for k, v in pred.items()},
            )
            save("scores.csv", rows)
            save("parameters.csv", parameters)
            save("tuning.csv", tuning)
    return rows


def read(name):
    import csv

    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def bootstrap(delta, groups, repeats=10000):
    """Одинаковый вес образцов, повторная выборка источников целиком."""
    unique, g = np.unique(groups, return_inverse=True)
    picks = np.random.default_rng(SEED).integers(len(unique), size=(repeats, len(unique)))
    estimates = np.bincount(g, weights=delta)[picks].sum(axis=1) / np.bincount(g)[picks].sum(axis=1)
    return np.percentile(estimates, [2.5, 97.5])


def summarize():
    rows = read("scores.csv")
    models = list(dict.fromkeys(r["model"] for r in rows))
    summary, pairs, sources, thresholds = [], [], [], []
    for model in models:
        runs = [r for r in rows if r["model"] == model]
        paired = {}
        for cut in CUTS:
            part = [r for r in runs if int(r["cut"]) == cut]
            main = [r for r in part if r["paired"] == "True"]
            paired[cut] = {r["sample"]: r for r in main}
            for subset, sample in [
                ("main", main),
                ("confirmed", [r for r in main if r["terminal"] == "False"]),
                ("early", [r for r in part if r["paired"] == "False"]),
            ]:
                if not sample:
                    continue
                metrics = {
                    key: np.mean([float(r[key]) for r in sample])
                    for key in ("mae", "rmse", "peak_abs", "common")
                }
                rates = {
                    f"within{p}": 100 * np.mean([float(r["relative"]) <= p for r in sample])
                    for p in (2, 5, 10)
                }
                summary.append(
                    dict(model=model, cut=cut, subset=subset, count=len(sample), **metrics, **rates)
                )
        for p in (2, 5, 10):
            passes = [
                r["cut"]
                for r in summary
                if r["model"] == model and r["subset"] == "main" and r[f"within{p}"] >= 90
            ]
            thresholds.append({"model": model, "tolerance": p, "first": min(passes, default="")})
        for left, right in [(2, 5), (2, 3), (3, 4), (4, 5)]:
            a, b = paired[left], paired[right]
            if a.keys() != b.keys():
                raise ValueError("Состав пар различается")
            delta = np.array([float(a[k]["common"]) - float(b[k]["common"]) for k in a])
            g = np.array([a[k]["source"] for k in a])
            low, high = bootstrap(delta, g)
            pairs.append(
                {
                    "model": model,
                    "start": left,
                    "end": right,
                    "delta": delta.mean(),
                    "low": low,
                    "high": high,
                    "improved": 100 * np.mean(delta > 0),
                }
            )
            if (left, right) == (2, 5):
                for group in np.unique(g):
                    ids = np.flatnonzero(g == group)
                    values = [float(r["common"]) for r in a.values() if r["source"] == group]
                    sources.append(
                        {
                            "model": model,
                            "source": group,
                            "count": len(ids),
                            "mae2": np.mean(values),
                            "mae5": np.mean(values) - delta[ids].mean(),
                            "delta": delta[ids].mean(),
                        }
                    )
    for name, table in [
        ("summary", summary),
        ("paired", pairs),
        ("sources", sources),
        ("thresholds", thresholds),
    ]:
        save(name + ".csv", table)
    return [r for r in summary if r["subset"] == "main"], pairs, sources


def compare_models():
    rows = [r for r in read("scores.csv") if r["paired"] == "True"]
    comparisons = []
    for cut in CUTS:

        def values(model, cut=cut):
            return {r["sample"]: r for r in rows if r["model"] == model and int(r["cut"]) == cut}

        for name, base in [("KRR", "MLP")] + [
            (label(law, m), ref) for law in LAWS for m in CONFIG for ref in (law, m)
        ]:
            a, b = values(name), values(base)
            delta = np.array([float(a[k]["common"]) - float(b[k]["common"]) for k in a])
            low, high = bootstrap(delta, [a[k]["source"] for k in a])
            comparisons.append(
                {
                    "model": name,
                    "reference": base,
                    "cut": cut,
                    "delta": delta.mean(),
                    "low": low,
                    "high": high,
                }
            )
    save("comparison.csv", comparisons)


def diagnostics():
    scores = read("scores.csv")
    audit = {r["sample"]: r for r in read("audit.csv")}
    params = {(r["sample"], r["cut"], r["law"]): r for r in read("parameters.csv")}
    selected = {
        (r["source"], r["cut"]): r["base"]
        for r in read("tuning.csv")
        if r["model"] == HS and r["chosen"] == "True"
    }
    coverage, grades, hs = [], [], []
    for cut in CUTS:
        for model in dict.fromkeys(r["model"] for r in scores):
            part = [r for r in scores if r["model"] == model and int(r["cut"]) == cut]
            main = [r for r in part if r["paired"] == "True"]
            g = np.array([r["source"] for r in main])
            hits = np.array([float(r["relative"]) <= 5 for r in main])
            low, high = bootstrap(hits * 100, g)
            shares = [100 * hits[g == s].mean() for s in np.unique(g)]
            coverage.append(
                {
                    "cut": cut,
                    "model": model,
                    "hits": hits.sum(),
                    "pct": 100 * hits.mean(),
                    "low": low,
                    "high": high,
                    "passed_sources": sum(v >= 90 for v in shares),
                    "worst": min(shares),
                }
            )
            for name, group in [
                ("main", main),
                ("early", [r for r in part if r["paired"] == "False"]),
            ]:
                types = np.array([audit[r["sample"]]["grade"].split()[0] for r in group])
                for grade in np.unique(types):
                    sub = [r for r, t in zip(group, types, strict=True) if t == grade]
                    grades.append(
                        {
                            "cut": cut,
                            "model": model,
                            "subset": name,
                            "grade": grade,
                            "count": len(sub),
                            "mae": np.mean([float(r["mae"]) for r in sub]),
                            "hits": sum(float(r["relative"]) <= 5 for r in sub),
                        }
                    )
            if model not in ("Voce", "Swift", HS, *VARIANTS):
                continue
            fits = [
                params[
                    r["sample"], r["cut"], selected[r["source"], r["cut"]] if model == HS else model
                ]
                for r in main
            ]
            err = np.array([float(r["common"]) for r in main])
            idx = err.argmax()
            high_n = np.array([float(f["n"]) >= 2 - 1e-7 for f in fits])
            high_b = np.array([float(f["b"]) >= 2999.999 for f in fits])
            hs.append(
                {
                    "cut": cut,
                    "model": model,
                    "fit_median": np.median([float(f["fit_rmse"]) for f in fits]),
                    "full": np.mean([float(r["mae"]) for r in main]),
                    "common": err.mean(),
                    "median": np.median(err),
                    "p95": np.percentile(err, 95),
                    "maximum": err[idx],
                    "worst": main[idx]["sample"],
                    "n2": high_n.sum(),
                    "b3000": high_b.sum(),
                    "n2_share": 100 * err[high_n].sum() / err.sum(),
                    "top10_share": 100 * np.sort(err)[-38:].sum() / err.sum(),
                }
            )
    save("coverage.csv", coverage)
    save("grades.csv", grades)
    save("hardening.csv", hs)
