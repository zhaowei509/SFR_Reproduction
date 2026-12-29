"""SFR case definitions. Published settings and seeds are in the replay plans."""
from __future__ import annotations

import copy
from pathlib import Path

import env  # noqa: F401  (puts SDTM-master on sys.path)
from run_default_optimized import Config

CONFIG_DIR = Path(__file__).resolve().parent / "config"

# --------------------------------------------------------------------------
# per-PDE canonical settings (paper-faithful unless a case says otherwise)
# --------------------------------------------------------------------------
PDE_SETTINGS = {
    "adv1d": dict(
        yaml="config_adv1d.yaml", model="periodicdnn", layers=[1, 2, 1000, 1],
        num_data=1000, mesh_test=513, dt=1e-3, stepper="rk4", evalgap=1, coef=1,
    ),
    "bur1d": dict(
        yaml="config_bur1d.yaml", model="periodicdnn", layers=[1, 4, 1000, 1],
        num_data=4097, mesh_test=513, dt=1e-4, stepper="bdf4-2", evalgap=100, coef=1,
    ),
    "ac1d": dict(
        yaml="config_ac1d.yaml", model="dnn", layers=[1, 1000, 1],
        num_data=4000, mesh_test=513, dt=1e-4, stepper="bdf4-2", evalgap=10, coef=1,
    ),
    "ac1d2": dict(
        yaml="config_ac1d2.yaml", model="dnn", layers=[1, 1000, 1],
        num_data=4097, mesh_test=513, dt=1e-3, stepper="bdf4-2", evalgap=10, coef=20,
    ),
    "ac2d": dict(
        yaml="config_ac2d.yaml", model="periodicdnn", layers=[2, 8, 1000, 1],
        num_data=4000, mesh_test=128, dt=1e-3, stepper="euler", evalgap=100, coef=1,
    ),
}

# --------------------------------------------------------------------------
# OMP / dictionary-evolution presets
# --------------------------------------------------------------------------
# v1 = current mainline (frozen; the 2026-06-16 Burgers run and the 2026-06-17
# ac1d2 run use exactly these numbers).
OMP_V1 = {
    "enabled": True,
    "version": "optimized",
    "backend": "qr",
    "history_window": 4,
    "trigger_mode": "loss_threshold",
    "loss_threshold": 1.0e-20,
    "trigger_period": 1,
    "start_step": 1,
    "min_refresh_gap": 5,
    "elite_size": 200,
    "elite_keep_ratio": 0.6,
    "local_ratio": 0.9,
    "shock_ratio": 0.1,
    "global_ratio": 0.0,
    "mutation_scale": 0.01,
    "bias_mutation_scale": 0.01,
    "global_mutation_scale": 0.02,
    "shock_multiplier": 2.0,
    "normalize_columns": True,
}

OMP_OFF = {"enabled": False}


def _with(base, **kw):
    out = dict(base)
    out.update(kw)
    return out


# --- 2026-11-04 refresh ablation ------------------------------------------
# All three arms refresh on exactly the same steps (periodic, gap 10) and pay
# exactly the same OMP cost.  What differs is only where the N-s non-inherited
# features are drawn from:
#   guided  : mutations around the OMP elites (current mainline)
#   redraw  : oblivious redraw from the current marginal (no elite influence)
#   restart : oblivious redraw with no inherited features (fixed 2026-11-10)
OMP_PERIODIC = _with(
    OMP_V1, trigger_mode="periodic", trigger_period=10, min_refresh_gap=1
)
OMP_REDRAW = _with(
    OMP_PERIODIC,
    local_ratio=0.0,
    shock_ratio=0.0,
    global_ratio=1.0,
    global_mutation_scale=1.0,  # match the *scale* of the current dictionary
)
OMP_RESTART = _with(OMP_REDRAW, elite_keep_ratio=0.0)

# --- under-resourced regime (width 200) -----------------------------------
# With 200 features the RNB approximation error is no longer hidden by the time
# integrator (see ResearchPlan.md Sec. 0.6), so the dictionary quality becomes
# visible in the global error.
OMP_W200 = _with(OMP_V1, elite_size=40)

# --- ablation at the v1 operating point ------------------------------------
# Periodic refresh every 10 steps (1000 refreshes) collapses the dictionary:
# with global_ratio=0 and mutation_scale=0.01 the pool loses rank after ~500
# refreshes and the least-squares solve returns NaN (run 11-04-13-01-27).
# So the ablation is run at the mainline trigger instead (loss_threshold,
# min_refresh_gap=5), which concentrates refreshes in the shock window.
OMP_REDRAW_V1 = _with(
    OMP_V1, local_ratio=0.0, shock_ratio=0.0, global_ratio=1.0,
    global_mutation_scale=1.0,
)
OMP_RESTART_V1 = _with(OMP_REDRAW_V1, elite_keep_ratio=0.0)

# --- oblivious resampling at a *good* fixed scale --------------------------
# The redraw arm above inherits the current dictionary's spread, which starts at
# r = 1 (a catastrophic scale, see ResearchPlan.md Sec. 0.5) and diverges.
# These two arms instead redraw at the scale of U[-20,20] (std = 20/sqrt(3)),
# i.e. the scale the adaptive baseline eventually settles on.  They answer the
# question the previous ablation could not: is OMP guidance needed *given a
# well-chosen scale*, or is the failure above purely a scale artefact?
FIXED_R20 = dict(
    local_ratio=0.0,
    shock_ratio=0.0,
    global_ratio=1.0,
    fixed_weight_scale=20.0 / 3 ** 0.5,
    fixed_bias_scale=1.0,
)
OMP_REINIT_R20 = _with(OMP_V1, elite_keep_ratio=0.0, **FIXED_R20)
OMP_REDRAW_R20 = _with(OMP_V1, elite_keep_ratio=0.6, **FIXED_R20)


# --------------------------------------------------------------------------
# cases
# --------------------------------------------------------------------------
# Each case: pde, optional adapt (None | "freq" | "grad"), optional omp dict,
# optional per-case overrides (coef / layers / dt / ...).
CASES = {
    # ---------------- linear advection (fast smoke test) -------------------
    "adv1d/fixed": dict(pde="adv1d"),
    "adv1d/omp_v1": dict(pde="adv1d", omp=OMP_V1),
    # ---------------- 1D Burgers (shock formation) -------------------------
    "bur1d/fixed_r1": dict(pde="bur1d", coef=1),
    "bur1d/fixed_r20": dict(pde="bur1d", coef=20),
    "bur1d/adapt_freq": dict(pde="bur1d", adapt="freq"),
    "bur1d/omp_v1": dict(pde="bur1d", omp=OMP_V1),
    # ---------------- 1D Allen-Cahn, periodic, sharp interfaces ------------
    "ac1d/fixed": dict(pde="ac1d"),
    "ac1d/adapt_freq": dict(pde="ac1d", adapt="freq"),
    "ac1d/omp_v1": dict(pde="ac1d", omp=OMP_V1),
    # ---------------- 1D Allen-Cahn, traveling wave (paper Sec. 4.3) -------
    "ac1d2/r20": dict(pde="ac1d2", coef=20),
    "ac1d2/r50": dict(pde="ac1d2", coef=50),
    "ac1d2/omp_v1": dict(pde="ac1d2", omp=OMP_V1),
    # ---------------- 2D Allen-Cahn (paper Sec. 4.4) -----------------------
    "ac2d/fixed": dict(pde="ac2d"),
    "ac2d/omp_v1": dict(pde="ac2d", omp=OMP_V1),
    # ---------------- refresh ablation: where do new features go? ----------
    # Same refresh schedule (every 10 steps) and same OMP cost in all three
    # arms; only the *placement* of the N-s new features differs.
    "bur1d/omp_ablate_guided": dict(pde="bur1d", omp=OMP_PERIODIC),
    "bur1d/omp_ablate_redraw": dict(pde="bur1d", omp=OMP_REDRAW),
    "bur1d/omp_ablate_restart": dict(pde="bur1d", omp=OMP_RESTART),
    # ---------------- ablation at the v1 operating point -------------------
    "bur1d/omp_ablate_guided_v1": dict(pde="bur1d", omp=OMP_V1),
    "bur1d/omp_ablate_redraw_v1": dict(pde="bur1d", omp=OMP_REDRAW_V1),
    "bur1d/omp_ablate_restart_v1": dict(pde="bur1d", omp=OMP_RESTART_V1),
    "bur1d/omp_ablate_reinit_r20": dict(pde="bur1d", omp=OMP_REINIT_R20),
    "bur1d/omp_ablate_redraw_r20": dict(pde="bur1d", omp=OMP_REDRAW_R20),
    # ---------------- under-resourced regime (width 200) -------------------
    "bur1d/w200_fixed_r1": dict(pde="bur1d", layers=[1, 4, 200, 1], coef=1),
    "bur1d/w200_fixed_r20": dict(pde="bur1d", layers=[1, 4, 200, 1], coef=20),
    "bur1d/w200_fixed_r50": dict(pde="bur1d", layers=[1, 4, 200, 1], coef=50),
    "bur1d/w200_adapt_freq": dict(
        pde="bur1d", layers=[1, 4, 200, 1], coef=1, adapt="freq"
    ),
    "bur1d/w200_omp": dict(pde="bur1d", layers=[1, 4, 200, 1], omp=OMP_W200),
}


def list_cases():
    return sorted(CASES.items())


def make_config(name, suite="paper", seed=12345, overrides=None):
    """Build (config, meta) for a registered case name."""
    if name not in CASES:
        raise KeyError("unknown case %r; available: %s" % (name, ", ".join(sorted(CASES))))
    spec = copy.deepcopy(CASES[name])
    pde = spec["pde"]
    if pde not in PDE_SETTINGS:
        raise KeyError("unknown pde %r" % (pde,))
    ps = PDE_SETTINGS[pde]

    config = Config(str(CONFIG_DIR / ps["yaml"]))
    config.common.device = "cuda:0"
    config.common.seed = int(seed)
    config.common.savedir = str(
        Path(__file__).resolve().parent.parent
        / "output" / "sdtm" / suite / name.replace("/", "__")
    )

    # PDE / model / data ---------------------------------------------------
    config.pde.type = pde
    config.model.type = spec.get("model", ps["model"])
    config.model.layers = list(spec.get("layers", ps["layers"]))
    config.data.num_data = int(spec.get("num_data", ps["num_data"]))
    config.data.mesh_test = int(spec.get("mesh_test", ps["mesh_test"]))
    config.stepper.method = spec.get("stepper", ps["stepper"])
    config.stepper.dt = float(spec.get("dt", ps["dt"]))
    config.stepper.set("startup", {"method": "reference"})
    config.optim.set("linear_solver", {"cache": True})
    config.eval.set("diagnostics", {"refresh": True})
    config.eval.evalgap = int(spec.get("evalgap", ps["evalgap"]))

    # initialisation scale -------------------------------------------------
    config.init.coef = spec.get("coef", ps["coef"])
    config.init.method = "uniform"

    # evaluation / logging -------------------------------------------------
    config.eval.plot = False
    config.eval.makegif = False
    config.eval.fft = False
    config.eval.log = False
    config.eval.savemodel = False
    config.eval.record_label = True
    config.optim.weight = 1e-20

    # adaptivity -----------------------------------------------------------
    config.optim.adapt_kw.adapt = spec.get("adapt", "None")
    config.optim.adapt_kw.set("tol", config.optim.adapt_kw.get("tol", 1e-8))
    config.optim.adapt_kw.set("rmax", config.optim.adapt_kw.get("rmax", 20))

    omp = spec.get("omp")
    if omp is None:
        config.optim.adapt_kw.set("omp", dict(OMP_OFF))
    else:
        config.optim.adapt_kw.set("omp", dict(omp))

    for key, value in list(overrides or []):
        config.set(key, value)

    meta = dict(
        case=name,
        suite=suite,
        pde=pde,
        model=config.model.type,
        adapt=config.optim.adapt_kw.adapt,
        omp_enabled=bool(config.optim.adapt_kw.omp.get("enabled", False)),
        omp_trigger=(config.optim.adapt_kw.omp.get("trigger_mode") if omp else None),
        omp_elite=(config.optim.adapt_kw.omp.get("elite_size") if omp else None),
        seed=int(seed),
        dt=float(config.stepper.dt),
        stepper=config.stepper.method,
        num_data=int(config.data.num_data),
        init_coef=float(config.init.coef),
    )
    return config, meta
