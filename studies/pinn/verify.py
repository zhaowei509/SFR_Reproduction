"""Rebuild the periodic PINN results from the recorded runs, with no GPU or solver."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean, mean, median
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE / "source"
RUNS = HERE / "records"
sys.path.insert(0, str(CODE))
import periodic_ref as reference

PILOTS = ("ca_deepdev2", "ca_deepdev3", "ca_compactdev3", "ca_shallowdev")
TESTS = ((2,1024,3), (3,512,3), (3,1280,3), (2,800,1), (3,1200,1))
CHECKPOINTS = [50000,100000,200000,250000,300000]
SOURCE = ("ca_core.py", "ca_run.py", "ca_opt.py", "periodic_ref.py", "verify_variant.py", "p2.json", "p3.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(out, name, headers, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers.split())
        w.writerows(rows)


def grid_data(dim):
    x = np.load(HERE / f"grid{dim}.npy", allow_pickle=False)
    eq = SimpleNamespace(**read(CODE / f"p{dim}.json")["tasks"][0])
    require(x.shape == (192**2 if dim==2 else 8192, dim), "Unexpected test-grid size")
    norms = [np.sum(reference.exact(x, j/100., eq)**2) for j in range(101)]
    return hashlib.sha256(x.tobytes()).hexdigest(), norms


def check_snapshot(record, grid, name):
    expected_hash, den = grid
    require(record["grid"] == expected_hash, name + ": unexpected test points")
    np.testing.assert_allclose(record["den2"], den, rtol=1e-11, atol=0, err_msg=name)
    nums = np.asarray(record["err2"])
    require(nums.shape == (101,) and np.isfinite(nums).all() and (nums>=0).all(), name)
    weights = np.ones(101)
    weights[[0,-1]] = .5
    est = math.sqrt((weights @ nums) / (weights @ record["den2"]))
    terminal = math.sqrt(nums[-1] / record["den2"][-1])
    for key, val in (("est",est), ("final",terminal), ("initial",math.sqrt(nums[0]/record["den2"][0]))):
        require(math.isclose(val, record[key], rel_tol=1e-10), name + ": " + key)
    require(record["seconds"]>0 and math.isfinite(record["gradient"]), name)
    return est, terminal


def traces(batch, tasks, grids):
    folder = RUNS / batch
    metadata = read(folder / "validation.json")
    require(metadata["code"]==digest(CODE / "ca_audit.py"), batch)
    names = {t["name"] for t in tasks}
    require(len(tasks)==len(names) and names==metadata["runs"].keys(), batch + ": missing run")
    for task in tasks:
        name = task["name"]
        dim, width, depth = task["dim"], task["width"], task["depth"]
        d = folder / name
        cfg, score, log = [read(d / f"{s}.json") for s in ("config","score","learning")]
        receipt = metadata["runs"][name]
        require(cfg["source"]=={f:digest(CODE / f) for f in SOURCE}, name + ": source digest")
        require(cfg["task"]==task==score["task"] and score["complete"] is True, name)
        require(receipt["score"]==digest(d/"score.json") and receipt["steps"]==digest(d/"learning.json"), name)
        require(task["scale"]==task["eps"]==1000 and task["gamma"]==.96 and
                task["interval"]==task["resample"]==5000 and (task["ic"],task["bulk"])==(512,1536), name)
        pilot = batch in PILOTS
        end = 45000 if pilot else 300000
        saves = [15000,30000,end] if pilot else CHECKPOINTS
        require(task["decay_every"]==(450 if pilot else 3000) and task["steps"]==end, name)
        require(task["snapshots"]+[end]==saves and sorted(map(int,score["snapshots"]))==saves, name)
        logs = log["steps"]
        require([t["step"] for t in logs]==[5,100,500]+list(range(5000,end+1,5000)), name)
        sec = [r["sec"] for r in logs]+[log["seconds"],score["seconds"]]
        require(all(y>x for x,y in zip([0]+sec,sec)), name+": nonmonotone training clock")
        redraw, threshold = [], (.1 if dim==2 else .05)
        for row in logs:
            lr = task["lr"]*.96**((row["step"]-1)//task["decay_every"])
            require(math.isclose(row["lr"], lr, rel_tol=1e-6), name + ": schedule")
            require(np.isfinite(row["valid"] + row["train"]).all(), name)
            if row["step"]%5000==0 and row["step"]<end and threshold<1:
                if row["minweight"]>threshold:
                    redraw.append(row["step"])
                    threshold += .1
        require(log["redraw"]==redraw, name + ": resampling steps")
        require(score["model"]==logs[-1]["sha"]==receipt["model"], name)
        if not pilot:
            model = d / "model300000.npz"
            require(digest(model)==score["model"], name + ": model hash")
            sizes = [2*dim+1] + [width]*depth + [1]
            with np.load(model, allow_pickle=False) as z:
                for i,(a,b) in enumerate(zip(sizes, sizes[1:])):
                    require(z[f"{i}.weight"].shape==(b,a) and z[f"{i}.bias"].shape==(b,), name)
                require(sum(z[k].size for k in z.files)==score["parameters"]==log["parameters"], name)
        rows = []
        for step in saves:
            rec = score["snapshots"][str(step)]
            e, f = check_snapshot(rec, grids[dim], name)
            timing = next(r for r in logs if r["step"]==step)
            require(len(timing["sha"])==64, name)
            train = score["seconds"] if step==end else timing["sec"]
            rows.append((dim,width,task["seed"],rec["grid"],step,e,train+rec["seconds"]))
        require(rows[-1][-1]==score["total"] and receipt["grid"]==rec["grid"], name)
        require(math.isclose(e,receipt["solution"],rel_tol=1e-10) and
                math.isclose(rec["gradient"],receipt["derivative"],rel_tol=1e-7), name)
        double, _ = check_snapshot(score["double"],grids[dim],name)
        require(abs(double-e)<max(3e-5,1e-3*e), name+": double-precision evaluation")
        yield task, d, logs, rows, (e, f, rec["gradient"], score["total"])


def rebuild(out):
    grids = {d:grid_data(d) for d in (2,3)}
    pilots = defaultdict(list)
    for batch in PILOTS:
        tasks = read(CODE / f"{batch}.json")
        for task, folder, logs, _, _ in traces(batch,tasks,grids):
            valid = [v["valid"][3]+1000*v["valid"][1] for v in logs[-3:]]
            k = task["dim"], task["width"], task["depth"]
            pilots[k].append([median(valid),task["lr"],valid,digest(folder/"learning.json")])
    pilot_rows = []
    for k, values in sorted(pilots.items()):
        expected = [.001,.00035] if k[2]==3 else [.002,.0007]
        require([r[1] for r in sorted(values)]==expected, f"Pilot ordering {k}")
        for _,lr,scores,_hash in sorted(values):
            pilot_rows.append([*k,lr,*scores,median(scores),lr==expected[0]])
    require(len(pilot_rows)==14,"Missing pilots")
    periodic, stats, reported = [], [], []
    for dim,width,depth in TESTS:
        batch = f"ca_full{dim}w{width}l{depth}"
        lock = read(CODE / (batch + ".lock"))
        plan = CODE / (batch + ".json")
        require(lock["frozen"]==digest(plan), batch + ": frozen plan")
        require(lock["records"]==sorted(pilots[dim,width,depth]), batch + ": pilot selection")
        tasks = read(plan)
        require(sorted(t["seed"] for t in tasks)==list(range(984001+100*dim,984006+100*dim)), batch)
        final=[]
        for t, _, _, rows, summary in traces(batch,tasks,grids):
            require((t["dim"],t["width"],t["depth"])==(dim,width,depth), batch)
            require(t["lr"]==lock["lr"]==lock["records"][0][1], batch + ": chosen rate")
            if depth==3:
                periodic.extend(rows)
            final.append(summary)
        es, terminal, grad, timings = zip(*final)
        summary = [100*geometric_mean(x) for x in (es,terminal,grad)]+[mean(timings)]
        stats.append([batch,*summary,100*min(es),100*max(es)])
        if dim==2 and depth==3:
            for label, formatted, value in zip(("Est (%)","E100 (%)","Gradient E100 (%)","Time (s)"),
                                                ("0.12453","0.3428","1.881","1705.10"),summary):
                decimals = len(formatted.split(".")[1])
                require(f"{value:.{decimals}f}"==formatted,label)
                reported.append([20, "PINN (3 x 1024)",label,formatted,value])
            require([f"{100*x:.4f}" for x in (min(es),max(es))]==["0.1000","0.1699"], batch)
        elif depth==3:
            printed = ("0.3841","572") if width==512 else ("0.2328","2540")
            require((f"{summary[0]:.4f}",f"{summary[3]:.0f}")==printed, batch)
        else:
            require(f"{summary[0]:.2f}"==("14.37" if dim==2 else "13.60"),batch)
    require(len(periodic)==75 and len(reported)==4,"Incomplete PINN result set")
    out.mkdir(parents=True,exist_ok=True)
    write(out,"periodic","dim width seed test_sha steps est seconds",periodic)
    write(out,"pilots","dim width depth lr loss35000 loss40000 loss45000 median chosen",pilot_rows)
    write(out,"final","batch est_pct terminal_pct gradient_pct seconds best_pct worst_pct",stats)
    write(out,"table_cells","table group metric_or_column reported recomputed",reported)
    print("Periodic PINNs: 14 pilots, 25 final models, 75 deep-network checkpoint scores. Table 20 and Appendix E.5 passed.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.out.resolve()==HERE or any(args.out.resolve().is_relative_to(x) for x in (CODE,RUNS)):
        parser.error("Write reports outside the source and record directories.")
    rebuild(args.out)
