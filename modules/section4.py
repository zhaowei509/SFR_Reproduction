"""Verify Tables 1–5, 7 and C.1 and selected diagnostics from the archived data.

Run python modules/section4.py from the package root. The only dependency
outside the standard library is NumPy. No solver is invoked. Output goes
to generated/sec4. An inconsistency raises an exception.

The reference CSV holds only printed entries. Each run contributes 101
frames with half weight at both endpoints. The geometric mean is used for
relative errors and the arithmetic mean for times and update counts.

In trajectory files, omp denotes SFR, fft denotes FFT-R and coef denotes
coefficient ranking. The five standard SFR runs on Burgers in Tables 4
and 5 reuse the same seeds. The two tables have separate timing records.
"""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import csv, json, zlib, math
import numpy as np

if not __debug__:
    raise RuntimeError("Assertions must be enabled. Run Python without -O.")
here = Path(__file__).resolve().parent
root = here.parent
out = root / "generated/sec4"
out.mkdir(exist_ok=True, parents=True)
E = root / "experiments/results"
A = E / "sdtm"
B = E / "rev20"
C = E / "jcp21"
S = A / "analyses"
X = E.parent / "cross"
J = lambda p: json.loads(p.read_bytes())
Z = lambda p: json.loads(zlib.decompress(p.read_bytes()))
sha = lambda p: sha256(p.read_bytes()).hexdigest()
csvread = lambda p: list(csv.DictReader(p.read_text(encoding="utf-8-sig").splitlines()))


def report(name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def close(x, y, tol=2e-11):
    np.testing.assert_allclose(x, y, atol=0, rtol=tol)


def gm(v):
    return np.exp(np.mean(np.log(v), axis=0))


def curves(a, b):
    a, b = np.array(a), np.array(b)
    assert (
        a.shape == b.shape == (101,) and np.all(np.isfinite(a + b)) and a.min() >= 0 and b.min() > 0
    )
    w = np.ones(101)
    w[[0, -1]] = 0.5
    return math.sqrt(w @ a / (w @ b)), math.sqrt(a[-1] / b[-1]), np.sqrt(a / b)


trs = []
times = []
cells = []
checks = []


def note(tag, measure, v):
    checks.append(dict(section=tag, check=measure, value=v))


def writetime(b, duration, runs):
    seconds = sum(x["seconds"] for x in runs)
    assert 0 < seconds <= duration
    times.append(
        dict(
            batch=b,
            n=len(runs),
            elapsed=duration,
            sum_timed=seconds,
            unattributed=duration - seconds,
        )
    )


def track(batch, problem, rule, seed, r, seconds, n, initial, m, dm=None):
    close(m[:2], [r["est"], r["final"]])
    if dm is not None:
        a = r.get("dx", {})
        close(dm[:2], [r["dx_est"], r["dx_final"]] if "dx_est" in r else [a["est"], a["final"]])
    assert seconds > 0 and len(initial) == 64 and len(r["raw_sha"]) == 64
    rec = dict(
        batch=batch,
        problem=problem,
        rule=rule,
        seed=seed,
        steps=n,
        seconds=seconds,
        updates=r["updates"],
        est=m[0],
        final=m[1],
        dx=dm[0] if dm else "",
        dx_final=dm[1] if dm else "",
        initial=initial,
        raw=r["raw_sha"],
    )
    trs.append(rec)
    return dict(**rec, rel=m[2], relx=dm[2] if dm else None, src=r)


reference = csvread(here / "section4_reference.csv")
printed = {(r["table"], r["row"], r["metric"]): r["printed"] for r in reference}
assert len(printed) == len(reference) == 270


def table(k, expected):
    """Check each entry to half a unit in the last reported digit."""
    for desc, labels, nums in expected:
        assert len(labels) == len(nums)
        for label, value in zip(labels, nums):
            key = str(k), desc, label
            if value is None:
                assert key not in printed
                continue
            text = printed.pop(key)
            mantissa, _, exponent = text.lower().partition("e")
            places = len(mantissa.partition(".")[2])
            tolerance = 0.50000001 * 10 ** (int(exponent or "0") - places)
            if str(k) == "1":
                tolerance = 0.0
            assert abs(value - float(text)) <= tolerance, (key, value, text)
            cells.append(dict(table=k, row=desc, metric=label, calculated=value, printed=text))


def vals(q, key):
    return np.array([v[key] for v in q])


def avg(q, key):
    return vals(q, key).mean()


def g(q, key):
    return gm(vals(q, key))


def batches(folder, b):
    p = folder / b
    m = J(p / "manifest.json")
    assert m["status"] == "complete" and len(m["runs"]) == len(m["plan"]) > 0
    rows = {}
    for job, t in zip(m["runs"], m["plan"]):
        assert job["id"] == t["id"] and job["id"] not in rows
        fn = p / (job["id"] + ".json")
        assert sha(fn) == job["sha"]
        r = J(fn)
        assert r["task"] == t and r["status"] == job["status"] in ("ok", "completed")
        rows[job["id"]] = r
    return rows, m["finished"] - m["started"]


runs = {}
groups = defaultdict(list)
plans = {}
for b in ("main500", "grad500", "ranking"):
    p = X / (b + ".json")
    plan = J(p)
    ar = Z(A / (b + ".z"))
    job = ar["job"]
    plans[b] = plan
    assert sha(p) == ar["plan"] == job["plan"] and job["completed"] == job["count"] == len(
        plan["cases"]
    ) == len(ar["rows"])
    assert job["status"] == "finished"
    for task, r in zip(plan["cases"], ar["rows"]):
        c = r["config"]
        name = r["id"]
        prob = c["problem"]
        seed = c["seed"]
        rule = name.split("_")[-1]
        assert (
            name == task["id"]
            and name not in runs
            and all(c[k] == v for k, v in task["config"].items())
        )
        assert (
            c["steps"] == r["step"] == r["stopped_at"]
            and c["n"] == 4097
            and c["eval_n"] == 4096
            and r["status"] == "completed"
        )
        assert r["updates"] == len(r["steps_updated"]) and r["solver"]["svd_fallbacks"] == 0
        assert r["solver"]["solves"] == c["steps"] + 1 + (
            0 if rule in ("fixed", "fft") else r["updates"]
        )

        def calc(pr=""):
            return curves(np.square(r[pr + "err"]), np.square(ar[pr + "norm"][prob]))

        rec = track(
            b,
            prob,
            rule,
            seed,
            r,
            r["wall"],
            r["step"],
            r["initial"],
            calc(),
            calc("dx_") if b == "grad500" else None,
        )
        rec.update(p=r.get("avg_kept"), sample=r["select_sample"])
        groups[(b, prob, rule)].append(rec)
        runs[name] = rec
    writetime(b, job["utc"] - job["start"], [v for v in trs if v["batch"] == b])
for b, p in plans.items():
    for (b0, prob, arm), vs in groups.items():
        if b == b0:
            assert sorted(v["seed"] for v in vs) == sorted(p["seeds"])
    for prob in {v["problem"] for v in trs if v["batch"] == b}:
        for seed in p["seeds"]:
            grouped = [
                v
                for v in trs
                if v["batch"] == b
                and v["problem"] == prob
                and v["seed"] == seed
                and v["rule"] != "fixed"
            ]
            assert (
                len(grouped) == (4 if b == "ranking" else 2)
                and len({v["initial"] for v in grouped}) == 1
            )
assert plans["main500"]["seeds"] == plans["grad500"]["seeds"]
ts = {2: [], 3: [], 4: [], 5: [], 7: []}
for i, b, ps in [
    (2, "main500", ["burgers", "ac", "transport"]),
    (3, "grad500", ["front", "hj"]),
    (4, "ranking", ["burgers", "ac", "transport"]),
]:
    for prob in ps:
        for arm in ["fixed", "fft", "omp"] if i != 4 else ["random", "coef", "budget", "omp"]:
            q = groups[b, prob, arm]
            if i == 2:
                lbl = "est final updates p time"
                nums = [
                    g(q, "est"),
                    g(q, "final"),
                    avg(q, "updates"),
                    avg(q, "p") if arm == "omp" else None,
                    avg(q, "seconds"),
                ]
            if i == 3:
                lbl = "est dx_est final dx_final time"
                nums = [g(q, k) for k in ["est", "dx", "final", "dx_final"]] + [avg(q, "seconds")]
            if i == 4:
                lbl = "est max updates sampling time"
                nums = [
                    g(q, "est"),
                    vals(q, "est").max(),
                    avg(q, "updates"),
                    avg(q, "sample"),
                    avg(q, "seconds"),
                ]
            ts[i].append((prob + " " + arm, lbl.split(), nums))
for k in [2, 3, 4]:
    table(k, ts[k])

pref = 0
gatehist = {}
firsts = []
for k, b0 in enumerate(["burg_equal", "phase_equal", "accept_transport", "accept_front"]):
    data, duration = batches(B, b0)
    isphase = k == 1
    gate = k >= 2
    block = {}
    g0 = defaultdict(list)
    if not gate:
        extra = batches(B, ["prefix_burg", "prefix_phase"][k])[0]
    for name, r in data.items():
        task = r["task"]
        seed = task["seed"]
        rule = task["rule"]
        config = r.get("args", r.get("config"))
        n = config["steps"]
        assert n == [10000, 1200, 8000, 4000][k]
        if not isphase:
            assert n == r["step"] == r["stopped_at"]
        initial = r["initial_sha"] if isphase else r["initial"]
        df = r.get("dx")
        m = curves(r["error2"], r["den2"])
        dm = curves(df["error2"], df["den2"]) if gate else None
        v = track(b0, b0, rule, seed, r, r["seconds"], n, initial, m, dm)
        if not gate:
            vs = extra[name]
            assert (
                vs["control"] == sha(B / b0 / (name + ".json"))
                and vs["raw_sha"] == r["raw_sha"]
                and vs["prefix_match"]
            )
            assert r["updates"] == len(r["prefixes"]) == len(vs["checks"]) == len(r["events"])
            for p1, p2 in zip(r["prefixes"], vs["checks"]):
                assert p1["step"] == p2["step"] and p1["p"] == p2["p"] == len(set(p1["ids"]))
                for alt in ("shared", "independent"):
                    pp = p2[alt]
                    assert (
                        pp["current"] <= 100
                        and (pp["previous"] > 100 or p1["p"] == 1)
                        and pp["passed"]
                        and pp["first"] == p1["p"]
                    )
                pref += 1
            v["p"] = np.mean([p["p"] for p in r["prefixes"]])
            close(v["p"], r["mean_p"])
        else:
            assert r["updates"] == len(r["events"]) == len(r["proposals"]) and all(
                r["proposals"][j]["step"] - r["proposals"][j - 1]["step"] >= config["gap"]
                for j in range(1, r["updates"])
            )
            rej = []
            for p1 in r["proposals"]:
                assert p1["rejected"] == (rule == "gate" and p1["after"] > p1["before"])
                if p1["rejected"]:
                    rej.append(p1["step"] / n)
            assert r["rejected"] == len(rej)
            v["rejected"] = len(rej)
            v["first"] = rej[0] if rej else 0
        block[(seed, rule)] = v
        g0[rule].append(v)
    writetime(b0, duration, [v for v in trs if v["batch"] == b0])
    for seed in {x[0] for x in block}:
        assert len({v["initial"] for (s, a), v in block.items() if s == seed}) == 1
        if gate:
            s0 = block[seed, "sfr"]
            s1 = block[seed, "gate"]
            t = s1["first"]
            assert t > 0.8
            firsts.append(t)
            tt = np.arange(101) / 100
            assert np.all(s1["rel"][tt < t] == s0["rel"][tt < t]) and np.all(
                s1["rel"][tt > t] > s0["rel"][tt > t]
            )
            assert s1["est"] > s0["est"] and s1["dx"] > s0["dx"]
            gatehist[b0.split("_")[1], seed] = (s0["rel"], s1["rel"], t)
        elif k == 0:
            assert (
                block[seed, "sfr"]["raw"]
                == groups["ranking", "burgers", "omp"][plans["ranking"]["seeds"].index(seed)]["raw"]
            )
    for arm in ["sfr", "gate"] if gate else ["random", "coef", "fresh", "sfr"]:
        q = g0[arm]
        assert len(q) == len({r["seed"] for r in q}) == 5
        groups[b0, b0, arm] = q
        if gate:
            ts[7].append(
                (
                    b0 + " " + arm,
                    ["proposed", "rejected", "est", "dx_est"],
                    [avg(q, "updates"), avg(q, "rejected"), g(q, "est"), g(q, "dx")],
                )
            )
        else:
            ts[5].append(
                (
                    b0 + " " + arm,
                    ["p", "updates", "est", "min", "max", "time"],
                    [
                        avg(q, "p"),
                        avg(q, "updates"),
                        g(q, "est"),
                        min(vals(q, "est")),
                        max(vals(q, "est")),
                        avg(q, "seconds"),
                    ],
                )
            )
    if gate:
        note("Table 7", b0 + " gate/SFR", g(g0["gate"], "est") / g(g0["sfr"], "est"))
    else:
        assert max(vals(g0["sfr"], "est")) < min(
            min(vals(g0[a], "est")) for a in ("fresh", "random", "coef")
        )
        note("Table 5", b0 + " fresh/SFR", g(g0["fresh"], "est") / g(g0["sfr"], "est"))
for k in [5, 7]:
    table(k, ts[k])
assert pref == 5660
note("C.3", "independent prefix checks", pref)
note("Fig 12", "earliest first rejection", min(firsts))

# Time histories, paired runs and maps as saved, independently of the plotting code.
idx = {x["src"]["id"]: x for x in runs.values()}


def lookup(block, arm, seed):
    return idx[block + "_" + str(seed) + "_" + arm]


names = {"Bt500": "burgers", "At500": "ac", "Tt500": "transport", "Ft500": "front", "Ht500": "hj"}
maps = np.load(S / "maps_layers.npz", allow_pickle=False)
plan = J(X / "maps_layers.json")
x = np.arange(4096) / 2048 - 1 + 0.5 / 2048
nreset = 0
nupd = 0
for block, prob in list(names.items())[:3]:
    ok = np.abs(x) < 0.05 if block != "Tt500" else np.abs(x) > 0.95
    end = 50 if block == "Bt500" else 100
    em = {}
    for arm in ("fixed", "fft", "omp"):
        lab = block + "_" + arm
        assert list(maps[lab + "_seeds"]) == plans["main500"]["seeds"]
        for item, at in zip(maps[lab], plan[lab]["output"]):
            close(
                np.sum(item**2),
                np.mean([runs[key]["src"]["err"][at] ** 2 for key in plan[lab]["cases"]]),
            )
            if at == end:
                em[arm] = item
        assert ok[em[arm].argmax()]
    for arm in ("fixed", "fft"):
        ratio = (em["omp"][ok] / em[arm][ok]).max()
        assert ratio < 0.001
        note("Fig 3", prob + " peak SFR/" + arm + " pointwise ratio on shaded subset", ratio)
    for seed in plans["main500"]["seeds"]:
        r = lookup(block, "omp", seed)
        ft = lookup(block, "fft", seed)
        nreset += sum(a > ft["src"]["steps_updated"][-1] for a in r["src"]["steps_updated"])
        nupd += r["updates"]
        assert r["est"] < min(ft["est"], lookup(block, "fixed", seed)["est"])
    note(
        "Table 2",
        prob + " FFT-R/SFR ratio",
        g(groups["main500", prob, "fft"], "est") / g(groups["main500", prob, "omp"], "est"),
    )
    note(
        "Table 2",
        prob + " mean SFR extra time",
        avg(groups["main500", prob, "omp"], "seconds")
        - avg(groups["main500", prob, "fft"], "seconds"),
    )
assert (nreset, nupd) == (1123, 1526)
note("Fig 4", "SFR steps after final FFT reset / SFR renewals", f"{nreset}/{nupd}")
# Store the curves used for Figs. 4, 6 and 7 directly from run histories.
history = []
for (batch, problem, method), rows in sorted(groups.items()):
    if batch not in ["main500", "grad500", "burg_equal", "phase_equal"]:
        continue
    for quantity in ["rel", "relx"] if batch == "grad500" else ["rel"]:
        series = vals(rows, quantity)
        means = gm(series)
        q25, median, q75 = np.percentile(series, [25, 50, 75], axis=0)
        for i in range(101):
            history.append(
                dict(
                    batch=batch,
                    problem=problem,
                    method=method,
                    quantity=quantity,
                    time_fraction=i / 100,
                    geometric_mean=means[i],
                    q25=q25[i],
                    median=median[i],
                    q75=q75[i],
                    minimum=series[:, i].min(),
                    maximum=series[:, i].max(),
                )
            )
report("error_histories", history)
nwin = sum(
    lookup("Bt500", "omp", s)["seconds"] < lookup("Bt500", "fft", s)["seconds"]
    for s in plans["main500"]["seeds"]
)
assert nwin == 9
note("C.2", "Burgers faster than FFT-R", nwin)
for block in ["Bt500", "At500", "Ft500"]:
    t = np.load(S / ("focus_" + block + ".npz"), allow_pickle=False)
    assert t["plan"] == sha(X / (str(t["study"]) + ".json"))
    assert all(runs[u]["raw"] == h for u, h in zip(t["cases"], t["sha"]))
    e = np.array(t["profile"], float)
    assert e.shape == (101, 512) and e.min() > 0
    close(e.mean(1), np.ones(101), 1e-7)
    peaks = [(np.argmax(e[-1, k * 256 : (k + 1) * 256]) + 0.5) / 256 - 1 + k for k in [0, 1]]
    note("Fig 10", block + " at T peaks (centers of displayed bins)", list(map(float, peaks)))
# Figure 12 compares complete paired histories after the first rejection.
accepted = []
for (problem, seed), (sfr, gate, first) in sorted(gatehist.items()):
    for i in range(101):
        accepted.append(
            dict(
                problem=problem,
                seed=seed,
                t=i / 100,
                first_rejection=first,
                sfr=sfr[i],
                gate=gate[i],
                ratio=gate[i] / sfr[i],
            )
        )
assert len(accepted) == 1010
report("acceptance_history", accepted)


def record(k, label, actual, expected, digits=None):
    if digits is None:
        assert actual == expected, (label, actual, expected)
    else:
        assert round(actual, digits) == expected, (label, actual, expected)
    note(k, label, actual)


wins = 0
budg = []
for prob in ("burgers", "ac", "transport"):
    q = groups["ranking", prob, "budget"]
    budg.extend(q)
    for a in ("random", "coef"):
        g0 = groups["ranking", prob, a]
        assert (
            (vals(q, "est") < vals(g0, "est")).all()
            and avg(q, "updates") < avg(g0, "updates")
            and g(g0, "est") > 7000 * g(q, "est")
        )
    q1 = groups["ranking", prob, "omp"]
    wins += sum(vals(q1, "est") < vals(q, "est"))
    if prob == "ac":
        record("Table 4", "Allen-Cahn budget / adaptive", g(q, "est") / g(q1, "est"), 7.6, 1)
record("Table 4", "adaptive wins over budget", wins, 14)
record("C.3", "fixed-budget OMP updates", sum(v["updates"] for v in budg), 1020)
record("C.3", "stops before cap", sum(v["src"]["smaller_support"] for v in budg), 2)
assert gm(vals(groups["burg_equal", "burg_equal", "sfr"], "rel"))[25:].max() < 1e-8
for a in ("random", "coef", "fresh", "sfr"):
    note("Fig 7", a + " phase final %", g(groups["phase_equal", "phase_equal", a], "final") * 100)
D = {}
gps = []
changes = []
for b in ("main500", "grad500"):
    records = Z(S / ("retained_" + b + ".z"))["rows"]
    for r in records:
        u = runs[r["case"]]
        assert r["same_sha"] and u["raw"] == r["raw_sha"] and u["seed"] in plans[b]["seeds"][:3]
        vv = r["measurements"]
        assert u["src"]["steps_updated"] == [t["step"] for t in vv]
        if b == "main500":
            assert vv[0]["kept"] < 100 and vv[-1]["kept"] > 250
            gps.extend([t["gains"] for t in vv])
        qr = [[] for i in range(3)]
        for i, v in enumerate(vv):
            D[r["case"], v["step"]] = v
            for ab in ("pre", "post"):
                close(v["loss_" + ab] * 4097 + v["penalty_" + ab], v["J_" + ab])
            qr[3 * (2 * i + 1) // (2 * len(vv))].append(v["J_post"] / v["J_pre"])
        med = list(map(np.median, qr))
        assert med[0] < med[1] < med[2]
        changes.append(med)
record("C.3", "recorded updates", len(D), 865)
record("C.3", "main trajectories updates", len(gps), 450)
for ix, c, ct in ((2, "coef", 428), (2, "random", 425), (-1, "coef", 321), (-1, "random", 227)):
    record("C.3", f"OMP vs {c} index {ix}", sum(v["omp"][ix] < v[c][ix] for v in gps), ct)
note("Fig 9a", "thirds, median over 15 runs", list(map(float, np.median(changes, 0))))
good = [t for t in D.values() if t["J_post"] < t["J_pre"]]
record("C.3", "objective decreases", len(good), 715)
record(
    "C.3",
    "objective decreases but mse increases",
    sum(v["loss_post"] > v["loss_pre"] for v in good),
    559,
)
replay = []
for b in ["copy_main", "copy_extra"]:
    for r in batches(C, b)[0].values():
        k = r["task"]["source_id"]
        assert runs[k]["raw"] == r["raw_sha"]
        assert [a["step"] for a in r["records"]] == runs[k]["src"]["steps_updated"]
        for v in r["records"]:
            assert v["p"] == D[k, v["step"]]["kept"]
            replay.append(v)
record("C.3", "beats pure copy bound", sum(q["jp"] * (501 - q["p"]) < q["jr"] for q in replay), 863)
record("C.3", "maximum removal ratio", max(math.sqrt(v["jr"] / v["j0"]) for v in replay), 99.998, 3)
record(
    "C.3", "maximum replacement ratio", max(math.sqrt(v["jp"] / v["j0"]) for v in replay), 12.953, 3
)
merged = up = favor = 0
for b, ne, eff in [("main500", 438, 43), ("grad500", 716, 28)]:
    o = Z(S / ("profile_" + b + ".z"))
    assert len(o["items"]) == 10
    allz = []
    per = []
    for item in o["items"]:
        key = item["case"]
        r = runs[key]
        assert item["raw"] == r["raw"]
        assert [u["step"] for u in item["rows"]] == [
            step for step in r["src"]["steps_updated"] if 0.1 <= step / r["steps"] <= 0.9
        ]
        q = []
        for v in item["rows"]:
            z = np.array(v["after"]) / v["before"]
            assert len(z) == 21 and z.min() > 0
            q.append(z)
            allz.append(z)
            if (key, v["step"]) in D:
                v0 = D[key, v["step"]]
                assert v0["loss_pre"] == v["loss0"] and v0["loss_post"] == v["loss1"]
                merged += 1
                if v0["J_post"] > v0["J_pre"]:
                    up += 1
                    favor += int(max(z[11:]) < 1)
        per.append(np.median(q, 0))
    qt = np.percentile(per, [25, 50, 75], axis=0).T
    assert qt.shape == (21, 3) and qt[11:, 1].max() < 1
    record("Fig 11", b + " improvement %", 100 * (1 - qt[-1, 1]), eff, 0)
    record("Fig 11", b + " events", len(allz), ne)
    if b == "grad500":
        record("Fig 11", "front reversal", sum(y[0] > 1 > y[-1] for y in allz), 245)
record("Fig 11", "common records", merged, 343)
record("Fig 11", "higher J", up, 47)
record("Fig 11", "all ten offsets improved despite higher J", favor, 39)
gain = batches(B, "gain")[0]
ret = batches(C, "retain")[0]
assert set(gain) == set(ret) and len(gain) == 27
draws = defaultdict(list)
partial = []
states = []
used = set()
for key, v in gain.items():
    r = ret[key]
    k = r["case"]
    p = r["p"]
    step = r["step"]
    assert all(v[t] == r[t] for t in ["frozen", "step", "case", "problem", "p", "phase"])
    assert len(v["samples"]) == len(r["samples"]) == 64 and p == D[k, step]["kept"]
    ud = runs[k]["src"]["steps_updated"]
    n = len(ud)
    assert (
        step
        in {"first": [ud[0]], "middle": [ud[(n - 1) // 2], ud[n // 2]], "last": [ud[-1]]}[
            v["phase"]
        ]
    )
    jr, j0 = v["jr"], v["j0"]
    tmp = []
    for i, (a, f) in enumerate(zip(v["samples"], r["samples"])):
        assert a["i"] == f["i"] == i and a["stream"] == f["stream"]
        assert f["A"]["J"] == a["archive"] and f["child"] not in used
        used.add(f["child"])
        for t in "ABC":
            close(f[t]["J"], f[t]["mse"] * 4097 + f[t]["penalty"])
        observed = jr - a["jp"]
        assert 0 < a["lower"] <= a["trial"] <= observed and a["variance"] >= 0
        close(
            [observed, a["lower"] + a["variance"], a["lower"] / observed, a["trial"] / observed],
            [a["gain"], a["trial"], a["coverage"], a["tighter"]],
        )
        for pr in (r["problem"], "All"):
            draws[pr].append(
                [a["jp"] < j0, 100 * a["lower"] / observed, 100 * a["trial"] / observed]
            )
        assert max(f["A"]["J"], f["B"]["J"]) <= r["j0"] * 1e4
        tmp.append(
            [
                f["B"]["J"] / f["A"]["J"],
                f["B"]["mse"] / f["A"]["mse"],
                f["C"]["J"] / f["A"]["J"],
                f["parents"],
                a["jp"] / j0,
            ]
        )
        partial.append(
            [f["C"]["J"] > r["j0"] * 1e4, r["phase"] == "last", f["A"]["J"] * (501 - p) < r["jr"]]
        )
    b1, b2, cr, _, _ = gm(tmp)
    a = np.array(tmp)
    states.append((b1, b2, cr, r["phase"] == "last"))
    if r["problem"] == "burgers" and p == 88 and r["phase"] == "first":
        record("Fig 8", "distinct parents at p=88", np.median(a[:, 3]), 42)
    if r["phase"] != "last":
        assert a[:, -1].max() < 1
    note(
        "Fig 8/9b",
        key + " B/A,C/A geometric means; 5,50,95th percentiles of J_after/J_before",
        [float(b1), float(cr), *np.percentile(a[:, -1], [5, 50, 95]).tolist()],
    )
tt = []
for prob in ("burgers", "ac", "transport", "All"):
    d = np.array(draws[prob])
    assert len(d) > 0
    tt.append(
        (
            prob,
            "draws improved p5 median p95 refined5 refined50 refined95".split(),
            [
                len(d),
                sum(d[:, 0]),
                *np.percentile(d[:, 1], [5, 50, 95]),
                *np.percentile(d[:, 2], [5, 50, 95]),
            ],
        )
    )
table("C.1", tt)
b1, b2, cr, last = np.array(states).T
record("Fig 8", "higher geometric J, B", sum(b1 > 1), 17)
record("Fig 8", "higher geometric mse, B", sum(b2 > 1), 25)
record("Fig 8", "higher geometric J, C", sum(cr > 1), 27)
assert sum(last) == 9 and min(b1[last == 1]) > 1
record("Fig 8", "median of last B/A", np.median(b1[last == 1]), 7.30, 2)
fails, last, under = np.array(partial).T
record("C.3", "copy bound beaten by SFR", under.sum(), 1727)
record("C.3", "violations C", sum(fails), 828)
record("C.3", "violations C at last states", sum(fails & last), 576)
# Validate the parameter grid against Table 1 without changing any source.
par = []
for pr in names.values():
    b = "grad500" if pr in ("front", "hj") else "main500"
    d = {a: groups[b, pr, a] for a in ("fixed", "fft", "omp")}

    def get(a, key):
        v = {r["src"]["config"][key] for r in d[a]}
        assert len(v) == 1
        return v.pop()

    nums = [
        get("omp", "width"),
        get("omp", "steps"),
        get("fixed", "r"),
        get("fft", "cap"),
        get("fft", "fft_tol"),
        get("omp", "tau"),
        get("omp", "gap"),
        get("omp", "sigma"),
    ]
    assert all(
        get(a, "width") == nums[0] and get(a, "steps") == nums[1] and get(a, "net") == "tanh"
        for a in d
    )
    par.append((pr, "M N r cap epsilon tau m sigma".split(), nums))
for arm in ("random", "coef", "fresh", "sfr"):
    for r in groups["phase_equal", "phase_equal", arm]:
        source = r["src"]["args"]
        assert [source[k] for k in "width steps n test r ridge kappa tau gap sigma".split()] == [
            180,
            1200,
            1600,
            4096,
            1.0,
            1e-20,
            100,
            1e-10,
            48,
            0.65,
        ]
par.append(
    (
        "phase_equal",
        "M N r cap epsilon tau m sigma".split(),
        [180, 1200, None, None, None, 1e-10, 48, 0.65],
    )
)
table(1, par)
assert not printed, list(printed)[:5]
for pr, n, r0 in [("front", 9, 14), ("hj", 10, 92)]:
    q = groups["grad500", pr, "omp"]
    a = groups["grad500", pr, "fft"]
    f = groups["grad500", pr, "fixed"]
    record(
        "Table 3",
        pr + " paired wins",
        sum(
            np.logical_and.reduce(
                [vals(q, k) < vals(base, k) for k in ("est", "dx") for base in (a, f)]
            )
        ),
        n,
    )
    record("Table 3", pr + " derivative FFT/SFR", g(a, "dx") / g(q, "dx"), r0, 0)
    for k in ("rel", "relx"):
        v = gm(vals(q, k))
        assert all((v[75:] < gm(vals(base, k))[75:]).all() for base in (a, f))
        if pr == "hj":
            assert v[40:].max() < (1e-8 if k == "rel" else 1e-6)
for a, val in [("fft", 1.21e-3), ("omp", 9.93e-9)]:
    lab = "Bt500_" + a
    peak = maps[lab][list(plan[lab]["output"]).index(50)].max()
    assert float("%.2e" % peak) == val
    note("Fig 3", "Burgers peak " + a, peak)
record("Table 4", "Allen-Cahn adaptive p", avg(groups["ranking", "ac", "omp"], "p"), 160.1, 1)
# Appendix C.2 tests the scale limit of FFT-R.
o = Z(E / "followup19/cap19.z")
d = defaultdict(dict)
assert (
    o["job"]["count"] == o["job"]["completed"] == len(o["rows"]) == 32
    and o["job"]["status"] == "finished"
)
for r in o["rows"]:
    c = r["config"]
    assert r["status"] == "completed" and r["step"] == r["stopped_at"] == c["steps"]
    m = curves(np.square(r["err"]), np.square(o["norm"][c["problem"]]))
    close(m[:2], [r["est"], r["final"]])
    if c["arm"] != "fft":
        continue
    f = r["fft_changes"]
    assert f[-1][1] == c["cap"] and all(u[1] < c["cap"] for u in f[:-1])
    d[c["problem"], c["cap"]][c["seed"]] = (m[0], f[-1][0] / r["step"])
for pr, cap in (("burgers", 14), ("transport", 12)):
    data = [d[pr, j * cap] for j in (1, 2, 4)]
    assert len(data[0]) == 4 and set(data[0]) == set(data[1]) == set(data[2])
    assert all(data[0][s][0] < data[2][s][0] for s in data[0])
    spread = np.ptp([np.median([p[1] for p in h.values()]) for h in data])
    assert spread < 0.001
    note("C.2", pr + " median spread", spread)

s = J(X / "validation_seeds.json")
assert s["primary"] == plans["main500"]["seeds"] and s["efficiency"] == plans["ranking"]["seeds"]
assert set(s["development"]).isdisjoint(v["seed"] for v in trs)
assert set(s["primary"]).isdisjoint(s["efficiency"])
pilot = Z(A / "prefix_dev.z")["rows"]
for pr in ("burgers", "ac", "transport"):
    cfg = groups["ranking", pr, "omp"][0]["src"]["config"]
    ls = [
        y
        for y in pilot
        if all(
            y["config"][k] == cfg[k]
            for k in (
                "problem",
                "net",
                "tau",
                "gap",
                "sigma",
                "width",
                "steps",
                "backend",
                "r",
                "arm",
            )
        )
    ]
    assert sorted(v["config"]["seed"] for v in ls) == s["development"]
    k0 = avg(ls, "avg_kept")
    for arm in ("random", "coef", "budget"):
        for row in groups["ranking", pr, arm]:
            assert row["src"]["config"]["K"] == round(k0, -1)
    note("Table 4", pr + " pilot count prior to rounding", k0)
# Link the 27 frozen snapshots without running any fitting or modifying them.
for key, v in gain.items():
    p = E / "followup19/parent19" / (key + ".npz")
    assert sha(p) == v["frozen"]
    with np.load(p, allow_pickle=False) as f:
        assert (
            f["w"].shape == (500, 4)
            and f["z"].shape == (4097, 4)
            and f["target"].shape == (4097, 1)
        )
        assert np.isfinite(f["target"]).all() and len(set(f["ids"])) == len(f["ids"]) == v["p"]
note("Fig 8/9", "snapshot checksums and retained set cardinality", len(gain))
# Verify reference norms against the finite element solution.
fem = E / "followup19/fem19/a55_k64_n1200.npz"
with np.load(fem, allow_pickle=False) as zf:
    y = zf["reference"]
    assert y.shape == (101, 4096)
    close(zf["t"], np.arange(101) * 8 / 100)
    norm2 = (y * y).sum(1)
for arm in ("sfr", "fresh", "coef", "random"):
    for row in groups["phase_equal", "phase_equal", arm]:
        r = row["src"]
        assert r["ref"] == sha(fem)
        close(norm2, r["den2"])
note("Table 5", "FEM matching denominator histories", 20)

cells.sort(key=lambda c: str(c["table"]))
for nm, rows in [
    ("trajectories", trs),
    ("timing", times),
    ("table_cells", cells),
    ("checks", checks),
]:
    report(nm, rows)
print(f"Verified Tables 1–5, 7 and C.1 ({len(cells)} entries, {len(trs)} trajectory records).")
