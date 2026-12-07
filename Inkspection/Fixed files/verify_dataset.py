"""Shows what Inkspection understood from a dataset folder before you run the benchmark.

    python scripts/verify_dataset.py data/findit
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inkspection.bench.datasets import describe, load_split, raw_annotation_example  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    root = Path(sys.argv[1])
    if not root.exists():
        print(f"{root} does not exist.")
        return 1
    info = describe(root)
    print(json.dumps(info, indent=2))
    problems = []
    for split, s in info["splits"].items():
        if "error" in s:
            problems.append(f"{split}: {s['error']}")
            continue
        if s["images"] == 0:
            problems.append(f"{split}: no image rows understood")
        if s["missing_files"]:
            problems.append(f"{split}: {s['missing_files']} listed image(s) not found, e.g. {s['missing_examples']} "
                            "(the benchmark skips these and records them in the results)")
        if s["forged"] and s["forged_with_boxes"] < s["forged"]:
            problems.append(f"{split}: {s['forged'] - s['forged_with_boxes']} forged image(s) have no boxes (localisation metrics will treat them as unlocalised)")
    lf = root / "train.txt"
    if lf.exists():
        with open(lf, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        print("\nFirst line of train.txt (columns):", rows[0][:8])
    if info["splits"].get("train", {}).get("images"):
        s = next((x for x in load_split(root, "train") if x.forged), None)
        if s:
            print(f"Example forged sample: {s.id}, boxes {s.boxes[:2]}, entities {s.entities[:3]}, modifications {s.modifications[:3]}")
    no_boxes = any(s.get("forged") and not s.get("forged_with_boxes") for s in info["splits"].values() if "error" not in s)
    if no_boxes:
        raw = raw_annotation_example(root)
        print("\nRaw annotation text of the first forged row (send this to fix the parser):")
        print(repr(raw[:700]) if raw else "  (empty)")
    blocking = [p for p in problems if "not found" not in p]
    if not problems:
        print("\nLooks good.")
    elif not blocking:
        print("\nLooks good, with notes:\n  " + "\n  ".join(problems))
    else:
        print("\nCheck these:\n  " + "\n  ".join(problems))
    if info["synthetic"]:
        print("This is SYNTHETIC data: fine for testing, not for reported results.")
    return 0 if not blocking else 1


if __name__ == "__main__":
    sys.exit(main())
