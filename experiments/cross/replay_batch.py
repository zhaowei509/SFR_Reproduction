"""List a native SDTM plan or run its cases in order in separate processes."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import zlib


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
ARCHIVES = {p.stem: p for p in (RESULTS / "sdtm").glob("*.z")}
ARCHIVES["cap19"] = RESULTS / "followup19" / "cap19.z"


def load(study):
    raw = (HERE / (study + ".json")).read_bytes()
    plan = json.loads(raw)
    archive = json.loads(zlib.decompress(ARCHIVES[study].read_bytes()))
    if plan["study"] != study or hashlib.sha256(raw).hexdigest() != archive["job"]["plan"]:
        raise ValueError(f"Unexpected plan for {study}")
    for name, expected in plan["source"].items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source mismatch for {study}: {name}")
    rows = {}
    for case, old in zip(plan["cases"], archive["rows"], strict=True):
        key = case["id"]
        if not key.isidentifier() or key in rows or key != old["id"]:
            raise ValueError(f"Invalid or out-of-order case in {study}: {key}")
        if any(old["config"][k] != v for k, v in case["config"].items()):
            raise ValueError(f"Case configuration differs from archive: {key}")
        rows[key] = old
    return rows


def run(args, rows):
    # paired.py changes its process's working directory. Resolve paths here and
    # use a fresh interpreter for each case to isolate solver hooks and RNGs.
    out = args.out.resolve()
    dest = out / args.study
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        report = csv.writer(stream)
        report.writerow(["case", "device", "status", "archived_est", "new_est",
                         "archived_wall_s", "new_wall_s", "same_initial_features",
                         "same_prediction_file"])
        for i, (key, old) in enumerate(rows.items(), 1):
            print(f"[{i}/{len(rows)}] {args.study} {key}", flush=True)
            subprocess.run([sys.executable, "-IB", "-u", str(HERE / "replay_native.py"),
                            "--study", args.study, "--case", key, "--device", args.device,
                            "--limit", str(args.limit), "--out", str(out)], cwd=HERE, check=True)
            item = json.loads((dest / key / (key + ".json")).read_bytes())
            if item["config"] != old["config"] or item["id"] != key:
                raise ValueError(f"Replayed configuration differs for {key}")
            same_initial = item["initial"] == old["initial"]
            if not same_initial:
                print(f"{key}: the initial features differ from the archived run.", flush=True)
            report.writerow([key, args.device, item["status"], old["est"],
                             item.get("metrics", {}).get("est"), old["wall"], item["wall"],
                             same_initial, item["raw_sha"] == old["raw_sha"]])
            stream.flush()
            if item["status"] != "completed":
                raise RuntimeError(f"{key} stopped with status {item['status']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="Check plans without importing the solver.")
    mode.add_argument("--run", action="store_true", help="Run one study or a subset of its cases.")
    parser.add_argument("--study", choices=sorted(ARCHIVES))
    parser.add_argument("--case", action="append", help="Repeat to select multiple case IDs.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path, help="New outputs go under OUT/STUDY.")
    parser.add_argument("--limit", type=float, default=2400, help="Time limit per solve in seconds.")
    args = parser.parse_args()
    if args.run and (not args.study or not args.out):
        parser.error("--run requires --study and --out")
    if args.run and not (HERE.parent / "SDTM-master").is_dir():
        parser.error("Run prepare.py with SDTM first, then use the script in that workspace.")
    if args.run and not (math.isfinite(args.limit) and args.limit > 0):
        parser.error("Choose a finite positive --limit")
    if not args.study:
        if args.case:
            parser.error("--case requires --study")
        for name in sorted(ARCHIVES):
            print(name, len(load(name)))
        return
    rows = load(args.study)
    if args.case:
        unknown = set(args.case) - rows.keys()
        if unknown or len(args.case) != len(set(args.case)):
            parser.error("Use distinct case IDs from the selected study.")
        rows = {key: row for key, row in rows.items() if key in args.case}
    if args.list:
        print(*rows, sep="\n")
        return
    if (args.out / args.study).exists():
        parser.error("Choose a new --out directory for this study.")
    run(args, rows)


if __name__ == "__main__":
    main()
