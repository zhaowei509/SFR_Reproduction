"""Build the SFR runtime locally from a reader's pinned public SDTM checkout."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

BASE = Path(__file__).resolve().parent
RECEIPT = "cdf656a7b60a22b72187265621af0d69878127156413095f047e15fe90ade710"


@contextmanager
def source_reader(source):
    if source.is_dir():
        yield lambda rel: (source / rel).read_bytes()
        return
    with ZipFile(source) as archive:
        # Read only the named inputs. Never extract a third-party archive.
        roots = [n[:-len("scripts/run_default.py")] for n in archive.namelist()
                 if n == "scripts/run_default.py" or n.endswith("/scripts/run_default.py")]
        if len(roots) != 1:
            raise ValueError("Choose the SDTM source ZIP or the directory containing scripts and src.")
        def read(rel):
            try:
                return archive.read(roots[0] + rel)
            except KeyError as exc:
                raise ValueError(f"Missing SDTM file: {rel}") from exc
        yield read


def edited(data, changes):
    # Indices refer to the original lines. An integer copies an upstream line,
    # a string supplies a new SFR line. Intervals are zero-based and half-open.
    old = data.decode("utf-8").splitlines(keepends=True)
    out, cursor = [], 0
    for start, end, insert in changes:
        if not cursor <= start <= end <= len(old):
            raise ValueError("Invalid SFR edit range")
        out.extend(old[cursor:start])
        out.extend(old[item] if isinstance(item, int) else item for item in insert)
        cursor = end
    out.extend(old[cursor:])
    return "".join(out).encode("utf-8")


def assemble(source, experiments, destination=None):
    plan = json.loads((BASE / "inputs.json").read_bytes())
    files = {}
    with source_reader(source) as read:
        for key, digest in plan["upstream"].items():
            data = read(key).replace(b"\r\n", b"\n")
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected SDTM file {key}. Check out {plan['revision']}.")
            files[key] = data
    for key, digest in plan["additions"].items():
        data = (BASE / "sfr" / key).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Changed SFR extension: {key}. Run verify.py --files-only.")
        files[key] = data
    for name, item in plan["edits"].items():
        files[name] = edited(files[item["base"]], item["replace"])
    del files["scripts/run_default.py"]  # only needed as an input to the SFR trainer
    # Python 3.10 and 3.11 require distinct delimiters in nested f-strings.
    name = "src/tools/callback.py"
    lines = files[name].splitlines(keepends=True)
    lines[168] = lines[168].replace(b'f"model{', b"f'model{").replace(b'.pth")}', b".pth')}")
    files[name] = b"".join(lines)
    receipt = dict(upstream=plan["revision"],
                   archived_manifest=sha256((experiments / "solver_hashes.json").read_bytes()).hexdigest(),
                   files={k: sha256(v).hexdigest() for k, v in files.items()})
    raw = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
    if sha256(raw).hexdigest() != RECEIPT:
        raise ValueError("The assembled SDTM runtime is inconsistent with the SFR release.")
    for key, data in files.items():
        if key.endswith(".py"):
            compile(data, key, "exec")
        if destination is not None:
            out = destination / "SDTM-master" / key
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as stream:
                stream.write(data)
    if destination is not None:
        (destination / "solver_runtime.json").write_bytes(raw)
    print(f"Verified {len(plan['upstream'])} public SDTM inputs and {len(files)} runtime files.")

