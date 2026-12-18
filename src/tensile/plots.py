import os

from .analysis import read
from .data import OUT, load_data, observe
from .laws import HS, shape

os.environ.setdefault("MPLCONFIGDIR", str(OUT.parent / ".mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#147766", "#b44618", "#315aa5", "#943874", "#c38a13", "#008ba5"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#818996",
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#dee5eb",
        "grid.linewidth": 0.6,
        "axes.titleweight": "bold",
        "axes.labelcolor": "#192839",
        "text.color": "#192839",
        "legend.frameon": False,
    }
)


def export(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=250, facecolor="white")
    plt.close(fig)


LABEL = {
    "Last": "Постоянный прогноз",
    "Swift": "Swift",
    "Voce": "Voce",
    "Hockett-Sherby": "Hockett–Sherby",
    "KRR": "KRR",
    "MLP": "MLP",
    **{
        law + "+" + method: law.replace(HS, "HS") + " + " + method
        for law in ("Voce", "Swift", HS)
        for method in ("KRR", "MLP")
    },
}


def plots(summary, pairs, sources):
    curves, audit = load_data()
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    for c in curves:
        grid = np.linspace(0, c.end, 130)
        a.plot(
            100 * grid,
            c.truth(grid),
            color=COLORS[0] if c.end > 0.05 else COLORS[1],
            lw=0.65,
            alpha=0.32,
        )
    for cut in (2, 5):
        a.axvline(cut, ls="--", lw=1, color="#192839")
    a.set(
        xlabel="Относительное удлинение, %",
        ylabel="Напряжение, МПа",
        title="До максимума нагрузки",
        xlim=(0, 25),
    )
    peaks = [r["peak_strain"] * 100 for r in audit if not r["copy_of"]]
    _, _, bars = b.hist(peaks, bins=np.arange(26), color=COLORS[0], edgecolor="white")
    for bar in bars[:5]:
        bar.set_facecolor(COLORS[1])
    b.set(
        title="Положение максимума",
        xlabel="Удлинение при максимуме, %",
        ylabel="Число образцов",
        xlim=(0, 25),
    )
    export(fig, "curves")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    for ax, models, title in zip(
        axes,
        [
            ["Last", "Voce", "Swift", "Hockett-Sherby"],
            ["MLP", "KRR", "Hockett-Sherby+KRR", "Hockett-Sherby+MLP"],
        ],
        ["Законы упрочнения", "Модели машинного обучения"],
        strict=True,
    ):
        for j, m in enumerate(models):
            values = [r["common"] for r in summary if r["model"] == m]
            ax.plot(
                [2, 3, 4, 5],
                values,
                marker=["o", "s", "^", "D"][j],
                color=COLORS[j],
                ls=["-", "--", "-.", ":"][j],
                ms=5,
                label=LABEL[m],
            )
        ax.set(
            title=title, xlabel="Измерено до, %", xticks=[2, 3, 4, 5], ylabel="MAE после 5%, МПа"
        )
        ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.25)
        ax.legend(fontsize=8, loc="upper right")
    export(fig, "errors")

    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 4.1), layout="constrained", width_ratios=[1.3, 1])
    rows = sorted([r for r in sources if r["model"] == "MLP"], key=lambda r: r["delta"])
    names = [
        r["source"].replace(" et al.", "").replace(" and ", " и ").replace("2018a; b", "2018")
        for r in rows
    ]
    values = [r["delta"] for r in rows]
    a.barh(names, values, color=[COLORS[0] if d >= 0 else COLORS[1] for d in values])
    a.tick_params(axis="y", labelsize=8)
    a.axvline(0, lw=0.8, color="black")
    a.set(title="Выигрыш MLP по сериям", xlabel="MAE при 2% минус MAE при 5%, МПа")
    b.axhline(90, color="#192839", ls="--", lw=1)
    for j, m in enumerate(["MLP", "KRR", "Hockett-Sherby+KRR", "Hockett-Sherby+MLP"]):
        b.plot(
            [2, 3, 4, 5],
            [r["within5"] for r in summary if r["model"] == m],
            color=COLORS[j],
            marker=["o", "s", "^", "D"][j],
            ls=["-", "--", "-.", ":"][j],
            label=LABEL[m],
        )
    b.set(
        title="Допуск 5% от максимума",
        ylabel="Доля образцов, %",
        xticks=[2, 3, 4, 5],
        xlabel="Измерено до, %",
        ylim=(79, 101),
    )
    b.legend(fontsize=8.5, loc="lower right", ncol=2, columnspacing=0.8)
    export(fig, "gain")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    with np.load(OUT / "forecast_2.npz") as first, np.load(OUT / "forecast_5.npz") as last:
        errors = np.abs(last["MLP"] - last["stress"]).mean(axis=1)
        for ax, i, title in zip(
            axes,
            [np.argsort(errors)[len(errors) // 2], errors.argmax()],
            ["Середина выборки по ошибке", "Наибольшая ошибка"],
            strict=True,
        ):
            sample = last["names"][i]
            c = next(c for c in curves if c.name == sample)
            x = np.linspace(0.005, c.end, 501)
            ax.plot(x * 100, c.truth(x), color="#192839", lw=1.8, label="Испытание")
            for j, record in enumerate([first, last]):
                k = np.flatnonzero(record["names"] == sample)[0]
                ax.plot(
                    100 * record["strain"][k],
                    record["MLP"][k],
                    color=COLORS[1 - j],
                    ls=["--", "-."][j],
                    lw=2,
                    label=["MLP по 2%", "MLP по 5%"][j],
                )
            ax.set(
                title=title + "\n" + sample,
                xlabel="Относительное удлинение, %",
                ylabel="Напряжение, МПа",
            )
            ax.legend(fontsize=8, loc="best")
    export(fig, "examples")

    # Пример с наибольшей ошибкой широкого варианта на общей сетке.
    sample = next(
        r["worst"] for r in read("hardening.csv") if r["model"] == "HS-wide" and r["cut"] == "2"
    )
    c = next(c for c in curves if c.name == sample)
    e, s = observe(c.strain, c.stress, 2)
    fits = {
        r["law"]: r for r in read("parameters.csv") if r["sample"] == sample and r["cut"] == "2"
    }
    t = s * (1 + e)
    p = np.log1p(e) - t / float(fits["HS-wide"]["E"])
    mask = p >= 0.002
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.55), layout="constrained")
    a.plot(100 * p[mask], t[mask], color="#192839", lw=1, label="Измерения")
    x = np.linspace(min(p[mask]), max(p[mask]), 200)
    with np.load(OUT / "forecast_2.npz") as f:
        i = np.flatnonzero(f["names"] == sample)[0]
        u = 100 * f["strain"][i]
        b.plot(u, f["stress"][i], lw=2, color="#192839", label="Измерения")
        for variant, color, style in [("HS-wide", COLORS[1], "--"), ("HS-200", COLORS[0], "-.")]:
            v = fits[variant]
            h, amp, k, n = (float(v[q]) for q in "abkn")
            label = "Предел b = " + variant.split("-")[1].replace("wide", "3000") + " МПа"
            a.plot(100 * x, h + amp * shape(HS, x, k, n), ls=style, lw=2, color=color, label=label)
            b.plot(u, f[variant][i], ls=style, lw=2, color=color, label=label)
    a.set(
        title="Подгонка по началу",
        xlabel="Пластическая деформация, %",
        ylabel="Истинное напряжение, МПа",
    )
    b.set(
        title="Прогноз по 2%",
        xlabel="Относительное удлинение, %",
        ylabel="Инженерное напряжение, МПа",
    )
    for ax in (a, b):
        ax.legend(fontsize=8, loc="upper left")
    export(fig, "hardening")

    peak_plots()


def peak_plots():
    raw = read("peak_scores.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.55), layout="constrained", sharey=True)
    for ax, method, title, color in zip(
        axes,
        ("MLP", "PeakKRR"),
        ("Пик на кривой MLP", "Прогноз координаты по KRR"),
        (COLORS[1], COLORS[0]),
        strict=True,
    ):
        rows = [r for r in raw if r["cut"] == "3" and r["model"] == method and r["horizon"] == "30"]
        ax.plot([4, 26], [4, 26], ls="--", color="#263747", lw=1.3)
        ax.scatter(
            [float(r["peak"]) for r in rows],
            [float(r["predicted"]) for r in rows],
            s=11,
            alpha=0.52,
            lw=0,
            color=color,
        )
        ax.set(
            xlim=(4, 26),
            ylim=(0, 31.5),
            title=title,
            xlabel="Удлинение в опыте, %",
            xticks=[5, 10, 15, 20, 25],
        )
    axes[0].set_ylabel("Прогноз удлинения в пике, %")
    export(fig, "location")
    data = read("fraction_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.65), layout="constrained", sharey=True)
    for ax, mode, title, xlabel in zip(
        axes,
        ("actual", "estimated"),
        ("Пик известен при обрезке", "Пик оценивает KRR"),
        ("Доля пути до пика, %", "Целевая доля пути до пика, %"),
        strict=True,
    ):
        rows = [
            r for r in data if r["mode"] == mode and r["subset"] == "main" and int(r["share"]) <= 30
        ]
        x = [int(r["share"]) for r in rows]
        ax.fill_between(
            x,
            [float(r["low"]) for r in rows],
            [float(r["high"]) for r in rows],
            color=COLORS[0],
            alpha=0.14,
        )
        ax.axhline(90, ls="--", color="#263747", lw=1.25)
        ax.plot(x, [float(r["rate"]) for r in rows], color=COLORS[0], marker="o", ms=3.5)
        ax.set(
            title=title,
            xlabel=xlabel,
            xlim=(9.5, 30.5),
            ylim=(60, 101),
            xticks=[10, 15, 20, 25, 30],
        )
    axes[0].set_ylabel("Образцы в допуске, %")
    export(fig, "fractions")
