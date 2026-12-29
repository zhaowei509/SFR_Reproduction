"""Run the original diagnostic hooks inside a prepared SDTM work tree."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="Existing separate SDTM workspace")
    parser.add_argument("action", choices=("check", "focus", "profile"))
    parser.add_argument("study", choices=("main500", "grad500"))
    parser.add_argument("--case", help="One archived run ID. Required for focus and profile.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    work = (args.workspace / "experiments/cross").resolve()
    if work.is_relative_to(ROOT) or not (work.parent / "SDTM-master").is_dir():
        parser.error("Prepare a separate SDTM workspace first.")
    if (args.action == "check") == bool(args.case):
        parser.error("Use --case only with focus and profile, where it is required.")
    study = args.study
    archive = ROOT / "experiments/results/sdtm"

    def records(name):
        return json.loads(zlib.decompress((archive / (name + ".z")).read_bytes()))

    focus_rows = records("analyses/retained_" + study)["rows"]
    profiles = records("analyses/profile_" + study)["items"]
    rows = focus_rows if args.action == "focus" else profiles
    chosen = {row["case"]: row for row in rows}
    if args.case == "list":
        print(*chosen, sep="\n")
        return
    for source, hashes in [
        ("focus.py", {r["instrumentation"] for r in focus_rows}),
        ("retained_probe.py", {r["source"] for r in focus_rows}),
        ("profile_test.py", {r["code"] for r in profiles}),
    ]:
        src = HERE / "probes" / source
        dst = work / source
        if {digest(src)} != hashes or (dst.exists() and digest(dst) != digest(src)):
            raise ValueError(f"Mismatched probe {source}")
        if not dst.exists():
            with dst.open("xb") as f:
                f.write(src.read_bytes())
    sys.path.insert(0, str(work))
    import sdtm_run as solver
    import focus
    import profile_test

    print("Verified runtime", solver.P.verify_solver())
    if solver.P.archive_manifest() != records(study)["job"]["sdtm"]:
        raise ValueError("Archived solver manifest mismatch")
    if args.action == "check":
        focus.observe("check", ["short"], args.device, test=True)
        profile_test.run(study, args.device, test=True)
        return
    if args.case not in chosen:
        parser.error("Choose one of " + ", ".join(chosen))
    prior = chosen[args.case]
    plan = work / (study + ".json")
    if digest(plan) != prior["plan"]:
        raise ValueError("Run plan differs from the archived experiment")
    spec = json.loads(plan.read_bytes())
    for source, expected in spec["source"].items():
        if digest(work / source) != expected:
            raise ValueError("Source mismatch for " + source)
    if args.action == "focus":
        out = work / (study + "_retained")
        if any(out.glob(args.case + "*")):
            parser.error("Run already present. Use a fresh workspace.")
        focus.observe(study, [args.case], args.device)
        print(out)
        return
    # Use the original per-step projection hook. The earlier batch driver
    # required an identical, locally regenerated trajectory for every seed.
    import residual_omp
    from threadpoolctl import threadpool_limits

    if study == "grad500":
        import extra_run
        extra_run.bind()
    residual_omp.bind()
    item, = [x for x in spec["cases"] if x["id"] == args.case]
    config = solver.parameters(args.case, **item["config"])
    out = work / (study + "_profile") / args.case
    out.mkdir(parents=True, exist_ok=False)
    setup = solver.setup
    events = []

    def capture(*a, **kw):
        return profile_test.capture(setup(*a, **kw), config, events, False)

    solver.setup = capture
    try:
        with threadpool_limits(limits=1):
            result = solver.run(out, config, args.device, limit=2400)
    finally:
        solver.setup = setup
    if result["status"] != "completed":
        raise RuntimeError(result["status"])
    solver.save(out / "profile.json", dict(
        code=digest(work / "profile_test.py"), plan=digest(plan), case=args.case,
        raw=result["raw_sha"], grad=result.get("dx_sha"), rows=events,
        same_trajectory=(result["raw_sha"] == prior["raw"] and
                         result.get("dx_sha") == prior["grad"]),
        same_profiles=(events == prior["rows"])))
    print(out)


if __name__ == "__main__":
    main()
