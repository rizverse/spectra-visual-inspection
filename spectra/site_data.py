"""Build the offline viewer's data file from aggregate benchmark exports."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("docs/assets"))
    parser.add_argument("--real", type=Path, default=Path("local/bottle"))
    args = parser.parse_args()
    paired = json.loads((args.assets / "paired-results.json").read_text(encoding="utf-8"))
    real = []
    for method in ("classical", "frozen"):
        path = args.real / f"{method}-summary.json"
        if path.is_file():
            real.append(json.loads(path.read_text(encoding="utf-8")))
    aggregate = json.dumps(dict(paired=paired, real=real), ensure_ascii=True, indent=2, allow_nan=False)
    (args.assets / "results.js").write_text("window.spectraResults = " + aggregate + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
