"""Compare repeated Google Benchmark runs using median elapsed time."""
import argparse
import json
import sys


def medians(path):
    with open(path, encoding="utf-8") as source:
        rows = json.load(source)["benchmarks"]
    result = {}
    for row in rows:
        if row.get("error_occurred"):
            raise ValueError(f"{path}: {row['error_message']}")
        if row.get("aggregate_name") != "median":
            continue
        scale = {"s": 1, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}[row["time_unit"]]
        result[row["run_name"]] = row["real_time"] * scale
    if not result:
        raise ValueError(f"{path}: no medians, use --benchmark_repetitions=5")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--limit", type=float, default=5.0, help="allowed slowdown in percent")
    args = parser.parse_args()
    before, after = medians(args.baseline), medians(args.candidate)
    failed = False
    for name, old in before.items():
        if name not in after:
            print(f"{name} missing")
            failed = True
            continue
        change = 100 * (after[name] / old - 1)
        print(f"{name} {change:+.1f}%")
        failed |= change > args.limit
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
