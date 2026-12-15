"""Run historical PanelTrace tests, benchmark and example in a local copy."""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys

from .io import write_json
from .metrics import mask_summary

V1 = Path(__file__).resolve().parents[1] / "v1"


def summarize(path):
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    report = {}
    for method in ("raw", "geometry", "aligned"):
        counts = [{key: int(row[f"{method}_{key}"]) for key in ("tp", "fp", "fn")} for row in rows]
        report[method] = dict(**mask_summary(counts),
                              clean_alerts=sum(row["kind"] == "clean" and count["fp"] > 0
                                               for row, count in zip(rows, counts)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("local/v1-run"))
    args = parser.parse_args()
    output = args.out.resolve()
    if output == V1.resolve():
        parser.error("Use a separate output directory")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("benchmark.py", "panel.py", "test_panel.py", "template.html"):
        shutil.copy2(V1 / name, output)
    commands = [
        ("tests", ["-m", "unittest", "-v"]),
        ("benchmark", ["benchmark.py"]),
        ("cli", ["panel.py", "reference.png", "photo.png"]),
    ]
    for name, command in commands:
        task = subprocess.run([sys.executable, *command], cwd=output, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (output / f"{name}.log").write_text(task.stdout, encoding="utf-8")
        print(task.stdout, end="")
        task.check_returncode()
    historical = summarize(V1 / "results.csv")
    reproduced = summarize(output / "results.csv")
    delta = {key: reproduced[key]["f1"] - historical[key]["f1"] for key in historical}
    identical = (V1 / "results.csv").read_bytes() == (output / "results.csv").read_bytes()
    result = dict(historical=historical, reproduced=reproduced, pixel_f1_delta=delta,
                  identical_csv_bytes=identical)
    write_json(output / "comparison.json", result)
    print(f"CSV byte-identical: {identical}. Pixel F1 delta: {delta}")


if __name__ == "__main__":
    main()
