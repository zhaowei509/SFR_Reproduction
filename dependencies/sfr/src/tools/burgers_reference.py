"""Independent Cole--Hopf quadrature for periodic Burgers, u(x,0)=-sin(pi*x).

For phi_0=exp(-cos(pi*x)/(2*pi*nu)), phi_t=nu*phi_xx and
u=-2*nu*phi_x/phi. Gaussian convolution gives the stable weighted mean
below. This is an oracle for diagnostics, not a general-purpose initializer.
"""
from functools import lru_cache
import numpy as np
from scipy.special import roots_hermite


@lru_cache(maxsize=8)
def _quadrature(nodes):
    z, w = roots_hermite(nodes)
    keep = w > 0
    return z[keep], np.log(w[keep])


def burgers_cole_hopf(x, t, nu=0.01 / np.pi, nodes=256):
    x = np.asarray(x, dtype=np.float64)
    if t < 0 or nu <= 0 or nodes < 8:
        raise ValueError("require t>=0, nu>0 and nodes>=8")
    if t == 0:
        return -np.sin(np.pi * x)
    z, logw = _quadrature(int(nodes))
    result = np.empty(x.size)
    # Bound working memory for large validation meshes.
    for start in range(0, x.size, 2048):
        s = x.reshape(-1)[start:start + 2048, None] + np.sqrt(4 * nu * t) * z
        logits = logw - np.cos(np.pi * s) / (2 * np.pi * nu)
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        result[start:start + 2048] = -(weights * np.sin(np.pi * s)).sum(axis=1) / weights.sum(axis=1)
    return result.reshape(x.shape)
