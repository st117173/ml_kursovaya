"""Числа для таблиц и сборка в исходном стиле spbu_diploma."""

import os
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .analysis import read
from .data import OUT, ROOT
from .plots import LABEL


def number(x):
    return f"{x:.2f}".replace(".", ",")


def tables(summary, pairs):
    common, full, gains = [], [], []
    for model, label in LABEL.items():
        rows = [r for r in summary if r["model"] == model]
        values = [number(r["common"]) for r in rows]
        common.append(" & ".join([label, *values]) + r" \\")
        full.append(" & ".join([label, *[number(r["within5"]) for r in rows]]) + r" \\")
    for row in pairs:
        if row["model"] == "MLP":
            values = [number(row[k]) for k in ("delta", "low", "high", "improved")]
            gains.append(f"{row['start']}--{row['end']} & " + " & ".join(values) + r" \\")
    extra = {"common": common, "tolerance": full, "gain": gains}

    def row(table, *items):
        extra.setdefault(table, []).append(" & ".join(map(str, items)) + r" \\")

    for model in ("KRR", "MLP"):
        row("remainder", model, *[number(r["mae"]) for r in summary if r["model"] == model])
    for r in read("coverage.csv"):
        if r["model"] in ("MLP", "KRR"):
            row(
                "rates",
                r["model"],
                r["cut"],
                r["hits"],
                number(float(r["pct"])),
                number(float(r["low"])) + "--" + number(float(r["high"])),
                r["passed_sources"],
                number(float(r["worst"])),
            )
    for r in read("hardening.csv"):
        if r["cut"] == "2" and r["model"] not in ("Swift", "Hockett-Sherby"):
            name = {
                "Voce": "Voce",
                "HS-wide": "HS, 3000",
                "HS-500": "HS, 500",
                "HS-200": "HS, 200",
                "HS-n1": r"HS, 3000, $n\le1$",
            }[r["model"]]
            row(
                "limits",
                name,
                *[number(float(r[k])) for k in ("fit_median", "full", "common", "median", "p95")],
            )
    for r in read("comparison.csv"):
        if r["cut"] in ("2", "5") and "+" in r["model"] and r["reference"] in ("KRR", "MLP"):
            row(
                "effects",
                LABEL[r["model"]],
                r["cut"],
                *[number(float(r[k])) for k in ("delta", "low", "high")],
            )
    pop = read("population.csv")
    for method in ("KRR", "MLP"):
        for cut in ("2", "3", "4", "5"):
            vals = [
                r["hits"] + "/" + r["count"]
                for r in pop
                if r["model"] == method
                and r["cut"] == cut
                and r["training"] in ("original", "eligible")
            ]
            row("population", method, cut, *vals)
    peaks = {
        (r["model"], int(r["cut"])): r
        for r in read("peak_summary.csv")
        if r["subset"] == "main" and r["horizon"] == "30"
    }
    for m, name in [
        ("Median", "Медиана обучения"),
        ("MLP", "Пик MLP"),
        ("KRR", "Пик KRR"),
        ("Swift+MLP", "Пик Swift + MLP"),
        ("PeakKRR", "KRR для удлинения"),
    ]:
        row("location", name, *[number(float(peaks[m, c]["mae_pp"])) for c in range(2, 6)])
    for c in range(2, 6):
        r = peaks["PeakKRR", c]
        row(
            "coordinates",
            c,
            *[number(float(r[k])) for k in ("mae_pp", "median_pp", "p90_pp", "height_mae")],
            r["within2"],
        )
    detail = {
        (r["mode"], int(r["share"])): r
        for r in read("fraction_summary.csv")
        if r["subset"] == "main"
    }
    for q in (13, 14, 15, 16, 20, 30, 40):
        a, b = (detail[m, q] for m in ("actual", "estimated"))
        row(
            "fractions",
            q,
            number(float(a["median_cut"])),
            a["hits"],
            number(float(a["rate"])),
            number(float(b["median_cut"])),
            b["hits"],
            number(float(b["rate"])),
        )
    for name, lines in extra.items():
        (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(summary, pairs, pdf=True):
    tables(summary, pairs)
    if not pdf:
        return
    env = os.environ.copy()
    env["TEXMFVAR"] = str(ROOT / ".texcache")
    if (ROOT / ".texmf").exists():
        env["TEXMFHOME"] = str(ROOT / ".texmf")
    with TemporaryDirectory() as folder:
        cmd = [
            "pdflatex",
            "-no-shell-escape",
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={folder}",
            "report.tex",
        ]
        for _ in range(3):
            job = subprocess.run(
                cmd,
                cwd=ROOT / "src/latex",
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if job.returncode:
                raise RuntimeError(job.stdout.decode(errors="replace")[-1600:])
        shutil.copyfile(os.path.join(folder, "report.pdf"), ROOT / "report.pdf")
    print("Готово. Таблицы и графики в results/, текст в report.pdf.")
