"""Калібрування дворівневого порогу відмови.

Нижній поріг не відкидає жодного питання з корпусу (із запасом LOW_MARGIN),
верхній відсікає HIGH_PERCENTILE% питань поза корпусом. Результат — <RAG_WORK>/thresholds.json,
його читає query.load_thresholds().

    python -m src.evaluation.calibrate                                              # вибірка
    python -m src.evaluation.calibrate --inside eval/sample_dev.json eval/dev_full.json   # повний корпус
"""
import argparse
from pathlib import Path

import numpy as np

from ..common import DEFAULT_QUESTIONS, ROOT, read_questions, write_json
from ..query import retrieve, thresholds_path

LOW_MARGIN = 0.03  # запас нижнього порогу під найслабшим питанням з корпусу
HIGH_PERCENTILE = 95  # верхній поріг: вище нього лише 5% питань поза корпусом


def calibrate(inside_files: list[Path], outside_file: Path, write: bool = True) -> dict:
    inside = [row["question"] for f in inside_files for row in read_questions(f)]
    outside = [row["question"] for row in read_questions(outside_file)]
    rel_in = np.array([retrieve(q, k=1)[1]["relevance"] for q in inside])
    rel_out = np.array([retrieve(q, k=1)[1]["relevance"] for q in outside])
    low = round(float(rel_in.min()) - LOW_MARGIN, 3)
    high = round(max(float(np.percentile(rel_out, HIGH_PERCENTILE)), low), 3)
    zones = {name: {"refused": float(np.mean(v < low)), "uncertain": float(np.mean((v >= low) & (v < high))),
                    "confident": float(np.mean(v >= high))} for name, v in (("inside", rel_in), ("outside", rel_out))}
    report = {"low": low, "high": high, "zones": zones,
              "inside_files": [str(f) for f in inside_files], "outside_file": str(outside_file),
              "relevance_inside": [round(float(v), 4) for v in rel_in],
              "relevance_outside": [round(float(v), 4) for v in rel_out]}
    print(f"в корпусі ({len(inside)}): min={rel_in.min():.3f} median={np.median(rel_in):.3f} | "
          f"поза корпусом ({len(outside)}): max={rel_out.max():.3f} median={np.median(rel_out):.3f}")
    print(f"пороги: low={low:.3f}, high={high:.3f}")
    for name, label in (("inside", "в корпусі"), ("outside", "поза корпусом")):
        z = zones[name]
        print(f"  {label:14} відмова {z['refused']:.0%} | попередження {z['uncertain']:.0%} | впевнено {z['confident']:.0%}")
    if write:
        write_json(thresholds_path(), report)
        print(f"Збережено: {thresholds_path()}")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inside", type=Path, nargs="+", default=[DEFAULT_QUESTIONS])
    p.add_argument("--outside", type=Path, default=ROOT / "eval" / "offtopic.json")
    p.add_argument("--dry-run", action="store_true", help="не записувати thresholds.json")
    args = p.parse_args()
    calibrate(args.inside, args.outside, write=not args.dry_run)


if __name__ == "__main__":
    main()
