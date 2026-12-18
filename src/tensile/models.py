"""Сравнение моделей на целых отложенных источниках испытаний."""

import warnings
from dataclasses import dataclass
from itertools import product

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import SEED, observe
from .laws import HS, LAWS, VARIANTS, fit

N = 51
# На обучение берём пять почти равноотстоящих запросов на образец.
TRAIN = np.array([0, 12, 25, 38, 50])
SEEDS = (SEED, SEED + 1, SEED + 2)
CONFIG = {
    "KRR": list(product((0.005, 0.015, 0.04), (0.02, 0.2))),
    "MLP": list(product(((12,), (24, 12)), (0.01, 0.1))),
}
BASES = ("Last", *LAWS)


def label(law, method):
    return method if law == "Last" else law + "+" + method


MODELS = (*BASES, *(label(l, m) for l in BASES for m in CONFIG))


@dataclass
class Batch:
    groups: np.ndarray
    paired: np.ndarray
    features: np.ndarray
    query: np.ndarray
    truth: np.ndarray
    physics: dict


def features(e, s, cut):
    profile = np.interp(np.linspace(0.005, cut / 100, 9), e, s)
    return np.r_[profile, profile[-1] - profile[-3], profile[-1] - profile[0]]


def prepare(curves, cut, *, direct_only=False):
    rows, inputs, grids = [], [], []
    pred = {law: [] for law in ("Last", "Voce", "Swift", *VARIANTS)}
    if direct_only:
        pred = {"Last": []}
    for c in curves:
        e, s = observe(c.strain, c.stress, cut)
        inputs.append(features(e, s, cut))
        # Обучение использует пять узлов первой сетки. Модель видит запросы по одному.
        full = np.linspace(cut / 100, c.end, N + 1)[1:]
        common = np.linspace(0.05, c.end, N + 1)[1:] if c.end > 0.05 else full
        grid = np.r_[full, common]
        grids.append(grid)
        pred["Last"].append(np.full_like(grid, s[-1]))
        if direct_only:
            continue
        voce = {cap: fit("Voce", e, s, cap=cap) for cap in (200, 500, 3000)}
        fits = {"Voce": voce[3000], "Swift": fit("Swift", e, s)}
        for key, (nmax, cap) in VARIANTS.items():
            fits[key] = fit(HS, e, s, nmax, cap, voce[cap])
        for law, model in fits.items():
            pred[law].append(model.predict(grid))
            a, b, k, n = model.params or (np.nan,) * 4
            rows.append(
                {
                    "sample": c.name,
                    "cut": cut,
                    "law": law,
                    "observed": e[-1],
                    "points": len(e),
                    "E": model.E,
                    "a": a,
                    "b": b,
                    "k": k,
                    "n": n,
                    "fit_rmse": model.error,
                    "fallback": not model.params,
                }
            )
    return Batch(
        np.array([c.source for c in curves]),
        np.array([c.end > 0.05 for c in curves]),
        np.array(inputs),
        np.array(grids),
        np.array([c.truth(g) for c, g in zip(curves, grids, strict=True)]),
        {name: np.array(x) for name, x in pred.items()},
    ), rows


def folds(batch):
    for group in np.unique(batch.groups):
        train = np.flatnonzero((batch.groups != group) & batch.paired)
        test = np.flatnonzero(batch.groups == group)
        yield train, test


def choose_variant(batch, train):
    return min(
        VARIANTS, key=lambda l: np.abs(batch.physics[l][train, :N] - batch.truth[train, :N]).mean()
    )


def design(batch, ids, law, cols):
    base = batch.physics[law][ids][:, cols]
    profile = np.repeat(batch.features[ids], base.shape[1], axis=0)
    X = np.column_stack((profile, batch.query[ids][:, cols].ravel()))
    if law != "Last":
        X = np.column_stack((X, (base - batch.physics["Last"][ids][:, cols]).ravel()))
    return X, base


def forecast(batch, train, test, law, method, params, seeds=SEEDS, validation=False):
    x, base = design(batch, train, law, TRAIN)
    z, ref = design(batch, test, law, slice(0, N if validation else 2 * N))
    y = batch.truth[train][:, TRAIN] - base
    return ref + predict_delta(x, y, z, method, params, seeds).reshape(ref.shape)


def predict_delta(x, target, z, method, params, seeds=SEEDS):
    """Масштабирование по обучению и прогноз для произвольных запросов z."""
    scaler = StandardScaler().fit(x)
    x, z = scaler.transform(x), scaler.transform(z)
    target = target.reshape(-1, 1)
    sy = StandardScaler().fit(target)
    y = sy.transform(target).ravel()
    if method == "KRR":
        gamma, alpha = params
        reg = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(x, y)
        out = np.concatenate([reg.predict(z[j : j + 1024]) for j in range(0, len(z), 1024)])
    else:
        layers, alpha = params
        runs = []
        for seed in seeds:
            reg = MLPRegressor(
                hidden_layer_sizes=layers,
                alpha=alpha,
                random_state=seed,
                activation="tanh",
                max_iter=80,
                learning_rate_init=0.008,
                batch_size=256,
                n_iter_no_change=12,
            )
            with warnings.catch_warnings():
                # Ограничиваем бюджет обучения 80 эпохами для каждой конфигурации.
                warnings.simplefilter("ignore", ConvergenceWarning)
                reg.fit(x, y)
            runs.append(reg.predict(z))
        out = np.mean(runs, axis=0)
    return sy.inverse_transform(out[:, None]).ravel()


def evaluate_fold(args):
    batch, cut, train, test = args
    source = batch.groups[test[0]]
    splits = [
        (train[i], train[j]) for i, j in GroupKFold(3).split(train, groups=batch.groups[train])
    ]
    variant = choose_variant(batch, train)
    predictions = {HS: batch.physics[variant][test]}
    tuned = []

    def record(name, ref, options, scores, best):
        for idx, params in enumerate(options):
            tuned.append(
                {
                    "source": source,
                    "cut": cut,
                    "model": name,
                    "base": ref,
                    "parameters": str(params),
                    "inner_mae": scores[idx],
                    "chosen": idx == best,
                }
            )

    record(
        HS,
        variant,
        list(VARIANTS.values()),
        [np.abs(batch.physics[k][train, :N] - batch.truth[train, :N]).mean() for k in VARIANTS],
        list(VARIANTS).index(variant),
    )
    with threadpool_limits(limits=1):
        for law in BASES:
            ref = variant if law == HS else law
            inner = [choose_variant(batch, i) if law == HS else law for i, j in splits]
            for method, options in CONFIG.items():
                name = label(law, method)
                scores = []
                for params in options:
                    errors = []
                    for (i, j), base in zip(splits, inner, strict=True):
                        y = forecast(batch, i, j, base, method, params, validation=True)
                        errors.append(np.abs(y - batch.truth[j, :N]).mean(axis=1))
                    scores.append(np.concatenate(errors).mean())
                best = int(np.argmin(scores))
                record(name, ref, options, scores, best)
                predictions[name] = forecast(batch, train, test, ref, method, options[best])
    print(f"  {cut}% · {source} · {len(test)}", flush=True)
    return test, predictions, tuned


def evaluate(batch, cut, pool):
    predictions = batch.physics.copy()
    tuned = []
    for test, preds, rows in pool.map(evaluate_fold, [(batch, cut, i, j) for i, j in folds(batch)]):
        for name, y in preds.items():
            if name not in predictions:
                predictions[name] = np.full_like(batch.truth, np.nan)
            predictions[name][test] = y
        tuned.extend(rows)
    if not all(np.isfinite(x).all() for x in predictions.values()):
        raise ValueError("Не все прогнозы получены")
    return predictions, tuned
