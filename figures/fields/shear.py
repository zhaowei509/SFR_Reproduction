"""Alternating shear fields and gradient errors, Figs. 23 and D.1."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as C

import curved

ROOT = Path(__file__).resolve().parents[2] / "experiments/results/followup19"


def figure(n):
    curved.style_settings()
    with np.load(ROOT / "refe19/reference.npz") as ref:
        ref_fields = ref["snapshots"]
        assert ref_fields.shape == (4, 192**2)
    if n == "23":
        return solutions(ref_fields)
    return gradients_panel(gradient_errors(ref_fields[-1]))


def mesh(n, shift=0.5):
    x = -1 + (np.arange(n) + shift) * 2 / n
    return (x[None, :] + 1j * x[:, None]).ravel()


def gradients(src, n):
    t = src.reshape(n, n)
    w = np.fft.fft2(t)
    k = 2j * np.pi * np.fft.fftfreq(n, 2.0 / n)
    return np.stack([np.fft.ifft2(w * c).real for c in (k[None, :], k[:, None])])


def evaluate(z, p, c, differentiate=False):
    x, y = np.pi * z.real, np.pi * z.imag
    sx, cx, sy, cy = np.sin(x), np.cos(x), np.sin(y), np.cos(y)
    features = np.column_stack((sx, cx, sy, cy))
    h = np.tanh(features @ p[:, :4].T + p[:, 4])
    if not differentiate:
        return np.column_stack([h, np.ones(len(z))]) @ c
    zero = np.zeros_like(x)
    dx = np.pi * np.column_stack((cx, -sx, zero, zero))
    dy = np.pi * np.column_stack((zero, zero, cy, -sy))
    return np.stack([np.column_stack(((1 - h * h) * (d @ p[:, :4].T), zero)) @ c for d in (dx, dy)])


def solutions(ref_fields):
    z = mesh(192)
    values = []
    with np.load(ROOT / "e19/export/tanh_755101_600.npz") as saved:
        for k in range(4):
            p, c = saved[f"sfr_p{k}"], saved[f"sfr_c{k}"]
            values.append(np.concatenate([evaluate(zz, p, c) for zz in np.array_split(z, 20)]))
    fig, axes = plt.subplots(2, 4, figsize=(7.45, 3.87))
    for j in range(4):
        for i, vals in enumerate([ref_fields, values]):
            ax = axes[i, j]
            im = ax.imshow(
                vals[j].reshape(192, 192),
                origin="lower",
                extent=[-1, 1, -1, 1],
                cmap=curved.field,
                vmin=-1,
                vmax=1,
                interpolation="bilinear",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(["Fourier", "SFR"][i], fontsize=11)
            if not i:
                ax.set_title(["$t=0$", "$t=1/3$", "$t=2/3$", "$t=1$"][j], fontsize=12, pad=5)
    fig.subplots_adjust(hspace=0.06, wspace=0.065, top=0.90, bottom=0.04, left=0.061, right=0.933)
    curved.colorbar(fig, fig.add_axes([0.952, 0.14, 0.013, 0.65]), im, [-1, -0.5, 0, 0.5, 1], "$u$")
    return fig


def gradient_errors(final_reference):
    z = mesh(192)
    ref = gradients(final_reference, 192)
    maps = [np.linalg.norm(ref, axis=0)]
    for method in ("tuned", "fixed", "sfr"):
        squared = []
        for seed in (755101, 755107, 755111, 755117, 755137):
            with np.load(ROOT / f"e19/export/tanh_{seed}_600.npz") as saved:
                p, c = saved[method + "_p3"], saved[method + "_c3"]
                parts = [evaluate(w, p, c, True) for w in np.array_split(z, 72)]
                diff = np.hstack(parts).reshape(2, 192, 192) - ref
                squared.append(np.sum(diff**2, axis=0))
        maps.append(np.sqrt(np.mean(squared, axis=0)))
    return maps


def gradients_panel(maps):
    fig = plt.figure(figsize=(4.78, 1.68))
    cool = C.LinearSegmentedColormap.from_list(
        "grad", ["#f8f7ef", "#b7d8de", "#69a9c2", "#286397", "#153967"]
    )
    titles = [r"Fourier $|\nabla u|$", r"Fixed, $r=1$", r"Fixed, $r=0.35$", r"SFR, $r=0.35$"]
    limits = [np.ceil(maps[0].max()), np.ceil(np.max(maps[1:]))]
    ims = []
    for i, (v, title) in enumerate(zip(maps, titles)):
        ax = fig.add_axes([0.013 + i * 0.247, 0.207, 0.232, 0.232 * 4.78 / 1.68])
        im = ax.imshow(
            v,
            origin="lower",
            extent=[-1, 1, -1, 1],
            cmap=curved.error if i else cool,
            vmin=0.0,
            vmax=limits[int(i > 0)],
            interpolation="none",
        )
        ims.append(im)
        ax.set_title(title, fontsize=9, pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.36)
    for j, (x, w) in enumerate([(0.026, 0.206), (0.274, 0.698)]):
        cax = fig.add_axes([x, 0.14, w, 0.032])
        bar = fig.colorbar(
            ims[j],
            cax=cax,
            orientation="horizontal",
            ticks=np.linspace(0, limits[j], 6 if j else 3),
            format="%g",
        )
        bar.ax.tick_params(labelsize=7.5, pad=1.5, length=1.7)
        bar.outline.set_linewidth(0.32)
    return fig
