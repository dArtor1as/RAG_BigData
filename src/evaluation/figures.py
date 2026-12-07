"""Графіки для звіту й презентації з уже пораховних результатів (нічого не перераховує).

    python -m src.evaluation.figures                       # results/full → results/figures

05_search_modes.png   — Recall@1 і Recall@5 для base / +rerank / +hyde / +hyde+rerank (eval_modes.csv)
06_stage_timings.png  — з чого складається час відповіді в кожному режимі (profiling.csv)
07_thresholds.png     — схожість питань з корпусу і поза ним та два пороги відмови (thresholds.json)
08_indexes.png        — швидкість і точність Flat / HNSW / IVF-PQ на мільйоні статей (index_benchmark.csv)
09_answers.png        — що система робить з питаннями з корпусу і поза ним (answers.csv), якщо файл є
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..common import ROOT, read_json  # noqa: E402
from .eval_modes import summary as modes_summary  # noqa: E402

# Категоріальна палітра в фіксованому порядку (перевірена на розрізнення при дальтонізмі) і нейтральні кольори.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, LIGHT_GRAY, INK, MUTED = "#9c9c9c", "#d9d9d9", "#191919", "#666666"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": LIGHT_GRAY, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _num(value: str) -> int | None:
    return int(float(value)) if value not in ("", None) else None


def search_modes(results: Path, out: Path) -> None:
    rows = _read_csv(results / "eval_modes.csv")
    for r in rows:
        for mode in ("base", "rerank", "hyde", "hyde_rerank"):
            r[mode] = _num(r[mode])
    stats = modes_summary(rows)
    n = len(rows)
    labels = ["base", "+rerank", "+hyde", "+hyde\n+rerank"]
    x = np.arange(len(stats))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for offset, key, color, name in ((-0.19, "recall_at_1", BLUE, "стаття на 1-му місці"),
                                     (0.19, "recall_at_5", ORANGE, "стаття в топ-5")):
        values = [s[key] / n * 100 for s in stats]
        bars = ax.bar(x + offset, values, width=0.36, color=color, label=name, edgecolor="white", linewidth=2)
        ax.bar_label(bars, labels=[f"{v:.0f}%" for v in values], padding=3, color=INK, fontsize=10)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% питань")
    ax.yaxis.grid(True, color="#efefef")
    ax.set_axisbelow(True)
    ax.set_title(f"Де опиняється потрібна стаття ({n} питань, повний корпус)")
    ax.legend(loc="upper left", ncols=2, bbox_to_anchor=(0, -0.12))
    fig.savefig(out / "05_search_modes.png")
    plt.close(fig)


def stage_timings(results: Path, out: Path) -> None:
    rows = _read_csv(results / "profiling.csv")
    model = rows[0]["model"]
    configs = list(dict.fromkeys(r["config"] for r in rows if r["model"] == model))
    parts = {"LLM: відповідь": ["llm"], "HyDE": ["hyde"], "reranker": ["rerank"],
             "пошук і перевірка цитат": ["encode", "search", "verify"]}
    colors = [BLUE, ORANGE, AQUA, GRAY]
    means = {c: {p: np.mean([sum(float(r[s]) for s in stages) for r in rows
                             if r["model"] == model and r["config"] == c]) for p, stages in parts.items()}
             for c in configs}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(configs))[::-1]
    left = np.zeros(len(configs))
    for (part, color) in zip(parts, colors):
        values = np.array([means[c][part] for c in configs])
        ax.barh(y, values, left=left, color=color, label=part, edgecolor="white", linewidth=2, height=0.6)
        left += values
    for yi, total in zip(y, left):
        ax.text(total + 0.15, yi, f"{total:.1f} с", va="center", color=INK, fontsize=10)
    ax.set_yticks(y, configs)
    ax.set_xlabel("секунд на питання (середнє)")
    ax.set_xlim(0, left.max() * 1.12)
    ax.xaxis.grid(True, color="#efefef")
    ax.set_axisbelow(True)
    ax.set_title(f"З чого складається час відповіді ({model}, CPU-енкодер)")
    ax.legend(loc="upper left", ncols=4, bbox_to_anchor=(0, -0.2), fontsize=9.5)
    fig.savefig(out / "06_stage_timings.png")
    plt.close(fig)


def thresholds(results: Path, out: Path) -> None:
    t = read_json(results / "thresholds.json")
    low, high = t["low"], t["high"]
    groups = [("поза корпусом", np.array(t["relevance_outside"]), ORANGE),
              ("з корпусу", np.array(t["relevance_inside"]), BLUE)]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    lo_x = min(min(v.min() for _, v, _ in groups), low) - 0.03
    hi_x = max(v.max() for _, v, _ in groups) + 0.02
    ax.axvspan(lo_x, low, color="#f6f6f6", zorder=0)
    ax.axvspan(low, high, color="#fdf3e0", zorder=0)
    for i, (name, values, color) in enumerate(groups):
        ax.scatter(values, i + rng.uniform(-0.22, 0.22, len(values)), s=22, color=color,
                   edgecolor="white", linewidth=0.8, zorder=3)
    for value, text, side in ((low, f"відмова ← {low:.3f}", "right"), (high, f"{high:.3f} → впевнено", "left")):
        ax.axvline(value, color=INK, linewidth=1, linestyle="--", zorder=2)
        ax.text(value + (0.004 if side == "left" else -0.004), 1.5, text, color=INK, fontsize=9.5,
                va="top", ha=side)
    ax.text((low + high) / 2, -0.45, "попередження", color=MUTED, fontsize=9, ha="center")
    ax.set_yticks([0, 1], [f"{name}\n({len(v)} питань)" for name, v, _ in groups])
    ax.set_ylim(-0.5, 1.55)
    ax.set_xlim(lo_x, hi_x)
    ax.set_xlabel("косинусна схожість питання з найближчою статтею")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Поріг відмови: де лежать питання з корпусу і поза ним")
    fig.savefig(out / "07_thresholds.png")
    plt.close(fig)


def indexes(results: Path, out: Path) -> None:
    rows = _read_csv(results / "index_benchmark.csv")
    names = {"flat": "Flat", "hnsw": "HNSW", "ivfpq": "IVF-PQ"}
    papers = int(rows[0]["papers"])
    fig, ax = plt.subplots(figsize=(7, 4))
    for r in rows:
        ms, recall, ram = float(r["mean_search_ms"]), float(r["recall_at_10_vs_flat"]) * 100, float(r["ram_mib"])
        ax.scatter(ms, recall, s=90, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        size = f"{ram / 1024:.1f} ГБ" if ram > 1024 else f"{ram:.0f} МБ"
        ax.annotate(f"{names[r['index']]}\n{ms:.2f} мс · {size} RAM", (ms, recall), xytext=(10, -4),
                    textcoords="offset points", color=INK, fontsize=10, va="top")
    ax.set_xscale("log")
    ax.set_xlim(0.15, 300)
    ax.set_xticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
    ax.minorticks_off()
    ax.set_ylim(0, 110)
    ax.set_xlabel("середній час пошуку, мс (логарифмічна шкала)")
    ax.set_ylabel("Recall@10 відносно Flat, %")
    ax.grid(True, color="#efefef")
    ax.set_axisbelow(True)
    ax.set_title(f"Індекси FAISS на {papers:,} статтях".replace(",", " "))
    fig.savefig(out / "08_indexes.png")
    plt.close(fig)


def answers(results: Path, out: Path) -> None:
    rows = _read_csv(results / "answers.csv")
    configs = list(dict.fromkeys(r["config"] for r in rows))
    panels = [
        ("inside", "Питання з корпусу", [
            ("процитувала потрібну статтю", BLUE, lambda r: r["refused"] == "False" and r["gold_cited"] == "True"),
            ("відповіла за іншими статтями", AQUA, lambda r: r["refused"] == "False" and r["gold_cited"] != "True"),
            ("відмовила", GRAY, lambda r: r["refused"] == "True")]),
        ("outside", "Питання поза корпусом", [
            ("відмова за порогом", GRAY, lambda r: r["refusal_reason"] == "low_score"),
            ("відмова LLM", "#5f5f5f", lambda r: r["refusal_reason"] == "llm"),
            ("відповіла з попередженням", YELLOW, lambda r: r["refused"] == "False" and r["confidence"] == "uncertain"),
            ("відповіла впевнено", ORANGE, lambda r: r["refused"] == "False" and r["confidence"] == "high")]),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.6), gridspec_kw={"hspace": 0.95})
    for ax, (kind, title, cats) in zip(axes, panels):
        y = np.arange(len(configs))[::-1]
        left = np.zeros(len(configs))
        n = 0
        for label, color, test in cats:
            values = []
            for c in configs:
                group = [r for r in rows if r["config"] == c and r["set"] == kind]
                n = len(group)
                values.append(sum(map(test, group)) / n * 100)
            values = np.array(values)
            ax.barh(y, values, left=left, color=color, label=label, edgecolor="white", linewidth=2, height=0.6)
            for yi, lft, v in zip(y, left, values):
                if v >= 7:
                    ax.text(lft + v / 2, yi, f"{v:.0f}%", ha="center", va="center", color=INK if color == YELLOW else "white",
                            fontsize=9.5, fontweight="bold")
            left += values
        ax.set_yticks(y, configs)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.set_title(f"{title} ({n})")
        ax.legend(loc="upper left", ncols=len(cats), bbox_to_anchor=(0, -0.22), fontsize=9.5)
    fig.savefig(out / "09_answers.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results" / "full")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "figures")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for make, needs in ((search_modes, "eval_modes.csv"), (stage_timings, "profiling.csv"),
                        (thresholds, "thresholds.json"), (indexes, "index_benchmark.csv"), (answers, "answers.csv")):
        if (args.results / needs).exists():
            make(args.results, args.out)
            print(f"{make.__name__}: готово")
        else:
            print(f"{make.__name__}: пропущено, немає {args.results / needs}")


if __name__ == "__main__":
    main()
