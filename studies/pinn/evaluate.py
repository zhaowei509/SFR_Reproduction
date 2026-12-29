"""Independent CPU evaluation of saved final PINN weights. No training or PyTorch."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "source"))
import periodic_ref as reference


def read(path):
    return json.loads(path.read_bytes())


def predict(x, t, layers, differentiate=False):
    """Float64 forward pass and reverse derivative of the scalar network output."""
    angle = np.pi * x
    h = np.empty((len(x), 1 + 2 * x.shape[1]))
    h[:, 0] = t
    h[:, 1::2] = np.sin(angle)
    h[:, 2::2] = np.cos(angle)
    outputs = []
    for w, b in layers[:-1]:
        h = np.tanh(h @ w.T + b)
        if differentiate:
            outputs.append(h)
    w, b = layers[-1]
    u = (h @ w.T + b)[:, 0]
    if not differentiate:
        return u, None
    derivative = w
    for h, (w, _) in zip(reversed(outputs), reversed(layers[:-1])):
        derivative = (derivative * (1.0 - h*h)) @ w
    return u, np.pi * (np.cos(angle) * derivative[:, 1::2]
                       - np.sin(angle) * derivative[:, 2::2])


def evaluate(folder, full):
    score = read(folder / "score.json")
    task = score["task"]
    model = folder / "model300000.npz"
    if hashlib.sha256(model.read_bytes()).hexdigest() != score["model"]:
        raise ValueError(f"Checkpoint hash mismatch in {folder.name}")
    with np.load(model, allow_pickle=False) as z:
        layers = [(z[f"{i}.weight"].astype(float), z[f"{i}.bias"].astype(float))
                  for i in range(1 + task["depth"])]
    dim = task["dim"]
    q = SimpleNamespace(**read(BASE / "source" / f"p{dim}.json")["tasks"][0])
    grid = np.load(BASE / f"grid{dim}.npy", allow_pickle=False)
    if hashlib.sha256(grid.tobytes()).hexdigest() != score["double"]["grid"]:
        raise ValueError("Grid mismatch")
    errors, denominators = [], []
    for step in (range(101) if full else [100]):
        chunks = [predict(grid[i:i+1024], step / 100, layers, step == 100)
                  for i in range(0, len(grid), 1024)]
        ref = reference.exact(grid, step / 100, q)
        errors.append(np.sum((np.concatenate([u for u, _ in chunks]) - ref)**2))
        denominators.append(np.sum(ref**2))
    ref_g = reference.gradient(grid, 1.0, q)
    grad = np.vstack([g for _, g in chunks])
    result = {"final": np.sqrt(errors[-1] / denominators[-1]),
              "gradient": np.linalg.norm(grad - ref_g) / np.linalg.norm(ref_g)}
    if full:
        weights = np.ones(101)
        weights[[0, 100]] = .5
        result["est"] = np.sqrt(np.dot(weights, errors) / np.dot(weights, denominators))
    # The paper uses FP32. Compare independent FP64 evaluation to the archived
    # double-precision evaluation of the very same FP32 parameter tensors.
    for key, value in result.items():
        np.testing.assert_allclose(value, score["double"][key], rtol=2e-7, atol=2e-10,
                                   err_msg=f"{folder.name} {key}")
    print(folder.name, "FP64", " ".join(f"{k}={v:.10g}" for k,v in result.items()), flush=True)
    row = {"batch": folder.parent.name, "id": folder.name}
    for key, value in result.items():
        row["stored_" + key] = score["double"][key]
        row["replayed_" + key] = value
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=sorted(p.stem for p in (BASE / "source").glob("ca_full*.json")))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path, help="Report directory outside this study.")
    parser.add_argument("--all-times", action="store_true", help="Full 101-time evaluation, substantially slower.")
    args = parser.parse_args()
    if args.out and args.out.resolve().is_relative_to(BASE):
        parser.error("Choose a report directory outside this study.")
    rows = []
    for path in sorted((BASE / "records").glob("ca_full*/*/score.json")):
        if args.batch and path.parent.parent.name != args.batch:
            continue
        if args.seed and read(path)["task"]["seed"] != args.seed:
            continue
        rows.append(evaluate(path.parent, args.all_times))
    if not rows:
        parser.error("No such batch/seed combination")
    if args.batch is None and args.seed is None and len(rows) != 25:
        raise ValueError("Expected 25 final PINN models.")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        filename = "full_fields.csv" if args.all_times else "terminal_fields.csv"
        with (args.out / filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Checked {len(rows)} final PINN models.")
