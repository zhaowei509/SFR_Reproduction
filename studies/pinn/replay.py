"""Prepare or execute an archived training plan in a new directory."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
BATCHES = sorted(p.stem for p in SOURCE.glob("ca_*.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=BATCHES, required=True)
    parser.add_argument("--seed", type=int, help="Restrict to this seed within the batch.")
    parser.add_argument("--out", type=Path, required=True, help="New external workspace.")
    parser.add_argument("--prepare-only", action="store_true", help="Copy and validate inputs without training.")
    args = parser.parse_args()
    out = args.out.resolve()
    root = HERE.parents[1] if HERE.parent.name=="studies" else HERE
    if out.exists() or out.is_relative_to(root):
        parser.error("Choose a new workspace outside the reproduction package.")
    plan = SOURCE / (args.batch + ".json")
    tasks = json.loads(plan.read_bytes())
    if args.seed is not None:
        tasks = [t for t in tasks if t["seed"] == args.seed]
        if not tasks:
            parser.error("The requested seed is absent from this batch.")
    out.mkdir(parents=True)
    for file in SOURCE.glob("*.py"):
        shutil.copyfile(file, out / file.name)
        compile(file.read_bytes(), file.name, "exec")
    for file in (SOURCE/"p2.json", SOURCE/"p3.json", plan):
        shutil.copyfile(file, out / file.name)

    batch = args.batch
    if args.seed is not None:
        batch += "_s" + str(args.seed)
        (out / (batch + ".json")).write_text(json.dumps(tasks,indent=2),encoding="utf-8")
    print(f"Prepared {len(tasks)} run(s) in {out}", flush=True)
    for script in ("ca_run.py","ca_audit.py"):
        command = [sys.executable, "-IB", script, batch]
        if args.prepare_only:
            print(f"python -IB {script} {batch}")
        else:
            subprocess.run(command, check=True, cwd=out)
    if not args.prepare_only:
        print(f"New records and prediction files: {out / 'ca' / batch}")


if __name__ == "__main__":
    main()
