"""Verify the study-specific SDTM inputs or create an isolated numerical workspace."""
import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import zipfile

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "experiments"
sys.path.insert(0, str(ROOT / "dependencies"))
from assemble import assemble


def checked_solver(source, destination=None):
    """Read original bytes, including CRLF, from the directory or the lab archive."""
    manifest = json.loads((EXP / "solver_hashes.json").read_bytes())
    if len(manifest) != 139:
        raise ValueError("Unexpected SDTM manifest. Check the release with verify.py --files-only.")
    archive = source / "frozen_source.zip"
    with ExitStack() as stack:
        store = stack.enter_context(zipfile.ZipFile(archive)) if archive.is_file() else None
        for rel, digest in manifest.items():
            if ".." in Path(rel).parts or Path(rel).is_absolute():
                raise ValueError(f"Invalid path in solver manifest: {rel}")
            key = "SDTM-master/" + rel
            path = source / rel
            compressed = path.with_suffix(path.suffix + ".gz")
            if store and key in store.namelist():
                stream = store.open(key)
            elif path.is_file():
                stream = path.open("rb")
            elif path.suffix == ".h5" and compressed.is_file():
                stream = gzip.open(compressed, "rb")
            else:
                raise ValueError(f"Missing SDTM input: {rel}. Use the study version with its data directory.")
            with stream, ExitStack() as handles:
                if destination is not None:
                    target = destination / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    output = handles.enter_context(target.open("xb"))
                h = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
                    if destination is not None:
                        output.write(block)
                if h.hexdigest() != digest:
                    raise ValueError(f"SDTM checksum mismatch: {rel}. Check the version and line endings.")
    print(f"Verified {len(manifest)} SDTM inputs including both loader datasets.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", nargs="?", type=Path, help="New directory outside this distribution.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--upstream", type=Path, help="Public SDTM checkout or GitHub source ZIP. See dependencies/README.md.")
    inputs.add_argument("--sdtm", type=Path, help="Original lab archive only. Use --upstream for GitHub.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-sdtm", action="store_true", help="Check all solver inputs without creating a workspace.")
    mode.add_argument("--require-sdtm", action="store_true", help="Stop if the study solver is unavailable.")
    mode.add_argument("--standalone", action="store_true", help="Prepare just the studies that run without SDTM.")
    args = parser.parse_args()
    source = args.upstream or args.sdtm
    if args.standalone and source:
        parser.error("Use --standalone without a solver path.")
    if source and not (source.is_dir() or (args.upstream and source.is_file())):
        parser.error(f"Solver input not found: {source}")
    if not source and (args.check_sdtm or args.require_sdtm):
        parser.error("Supply the public SDTM with --upstream PATH (see dependencies/README.md).")
    try:
        if args.check_sdtm:
            if args.workspace:
                parser.error("Omit the workspace with --check-sdtm.")
            if args.upstream:
                assemble(source, EXP)
            else:
                checked_solver(source)
            return
        if not args.workspace:
            parser.error("Specify a new workspace or use --check-sdtm.")
        out = args.workspace.resolve()
        if (out.exists() or out.is_relative_to(ROOT) or
                (source is not None and out.is_relative_to(source.resolve()))):
            parser.error("Choose a new path outside the distribution and solver folders.")
        out.parent.mkdir(parents=True, exist_ok=True)
        # Publish the workspace only once all dependencies have passed their checks.
        with TemporaryDirectory(prefix=".sfr-", dir=out.parent) as temp:
            work = Path(temp) / "work"
            exp = work / "experiments"
            if args.upstream:
                assemble(source, EXP, exp)
            elif source:
                checked_solver(source, exp / "SDTM-master")
            else:
                print("Preparing standalone studies only. SDTM-based studies will be unavailable.")
            shutil.copytree(EXP, exp, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", ".DS_Store", "*.pyc", "SDTM-master", "solver_runtime.json"))
            for key in ("parent19", "refc19", "refe19", "fem19"):
                shutil.copytree(exp / "results" / "followup19" / key, exp / "cross" / key)
            work.rename(out)
        print(f"Prepared {out}. New numerical outputs stay separate from the distribution.")
    except (OSError, EOFError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
