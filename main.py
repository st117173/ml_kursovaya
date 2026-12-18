"""Воспроизведение расчётов, рисунков и текста курсовой работы."""

import argparse

from tensile.analysis import compare_models, diagnostics, run, summarize
from tensile.extension import run_extension, summarize_extension
from tensile.sensitivity import sensitivity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse", action="store_true", help="Собрать отчёт по сохранённым прогнозам"
    )
    parser.add_argument("--no-pdf", action="store_true", help="Не запускать pdfLaTeX")
    args = parser.parse_args()
    if not args.reuse:
        run()
        sensitivity()
        run_extension()
    from tensile.plots import plots
    from tensile.report import build

    summary, pairs, sources = summarize()
    compare_models()
    diagnostics()
    summarize_extension()
    plots(summary, pairs, sources)
    build(summary, pairs, pdf=not args.no_pdf)


if __name__ == "__main__":
    main()
