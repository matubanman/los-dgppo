"""Choose one common outer CBF gain on the development maps only."""
import argparse
import csv
from pathlib import Path

from .maps import layouts
from .run import STEPS, evaluate, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    path = parser.parse_args().out
    path.parent.mkdir(parents=True, exist_ok=True)
    gains = (.1, 1., 5., 10.)
    scores = {g: [0, 0, 0.] for g in gains}
    with path.open("x", newline="") as fp:
        writer = None
        for case, steps in STEPS.items():
            states, _ = layouts(case, 7341, 64)
            for gain in gains:
                data, _ = evaluate(states, "dec_cbf_qp", steps, alpha=gain)
                row = dict(case=case, seed=7341, alpha=gain, **metrics(data))
                if writer is None:
                    writer = csv.DictWriter(fp, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                fp.flush()
                scores[gain][0] += int(row["joint"])
                scores[gain][1] += int(row["safe"] + row["los"])
                scores[gain][2] -= float(row["cost"])
                print(case, gain, "joint/safe/los", row["joint"], row["safe"], row["los"])
    print("Scores (joint, safe+los, -cost):", scores)
    print("Selected gain:", max(scores, key=scores.get))


if __name__ == "__main__":
    main()
