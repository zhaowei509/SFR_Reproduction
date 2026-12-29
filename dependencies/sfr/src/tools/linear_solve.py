"""Checked least squares with an optional, bounded QR/SVD factor cache."""

import math
import torch


class NumericalFailure(FloatingPointError):
    """A numerical result cannot be used as a PDE state."""


def require_finite(value, name):
    if not bool(torch.isfinite(value).all()):
        raise NumericalFailure(f"non-finite {name}")


def tensor_stamp(tensor):
    return (id(tensor), tensor.data_ptr(), tensor._version, tuple(tensor.shape),
            str(tensor.dtype), str(tensor.device))


class LeastSquaresSolver:
    """Cache one matrix factorization; never form normal equations or an inverse.

    The caller must invalidate the feature matrix when its generating dictionary,
    points or row weights change. Matrix replacement/in-place writes and lambda
    changes are also detected here. A retained source reference prevents id reuse.
    """

    def __init__(self, cache=False, rcond=None):
        self.cache = bool(cache)
        self.rcond = None if rcond is None else float(rcond)
        if self.rcond is not None and self.rcond < 0:
            raise ValueError("rcond must be nonnegative")
        self.stats = dict(solves=0, cache_hits=0, factorizations=0,
                          svd_fallbacks=0, invalidations=0)
        self.invalidate(count=False)

    def invalidate(self, count=True):
        self._key = None
        self._source = None
        self._augmented = None
        self._factor = None
        if count:
            self.stats["invalidations"] += 1

    def solve(self, A, b, weight=0.0, allow_cache=True):
        if A.ndim != 2 or b.ndim != 2 or b.shape[0] != A.shape[0]:
            raise ValueError("expected A=(m,n), b=(m,k)")
        if A.dtype != b.dtype or A.device != b.device:
            raise ValueError("A and b must have matching dtype and device")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("regularization weight must be finite and nonnegative")
        require_finite(b, "least-squares RHS")
        use_cache = self.cache and allow_cache
        key = (tensor_stamp(A), float(weight), self.rcond)
        with torch.no_grad():
            hit = use_cache and self._key == key
            if hit:
                augmented = self._augmented
                self.stats["cache_hits"] += 1
            else:
                require_finite(A, "least-squares matrix")
                augmented = A.detach()
                if weight:
                    eye = torch.eye(A.shape[1], dtype=A.dtype, device=A.device)
                    augmented = torch.cat([augmented, math.sqrt(weight) * eye])
            rhs = b.detach()
            if weight:
                rhs = torch.cat([rhs, b.new_zeros((A.shape[1], b.shape[1]))])

            if not use_cache:
                coef = torch.linalg.lstsq(augmented, rhs, rcond=self.rcond).solution
            else:
                if not hit:
                    self._build_factor(augmented)
                    self._key, self._source = key, A
                    self._augmented = augmented
                kind, left, right = self._factor
                if kind == "qr":
                    coef = torch.linalg.solve_triangular(right, left.T @ rhs, upper=True)
                else:
                    # right = V / s for retained singular directions only.
                    coef = right @ (left.T @ rhs)
            require_finite(coef, "least-squares coefficients")
            self.stats["solves"] += 1
        return coef, augmented, rhs

    def _build_factor(self, A):
        self.stats["factorizations"] += 1
        cutoff = self.rcond
        if cutoff is None:
            cutoff = torch.finfo(A.dtype).eps * max(A.shape)
        if A.shape[0] >= A.shape[1]:
            Q, R = torch.linalg.qr(A, mode="reduced")
            require_finite(R, "QR factor")
            diag = R.diagonal().abs()
            if bool(diag.min() > cutoff * R.abs().max()):
                self._factor = ("qr", Q, R)
                return
        # Explicit rank-revealing fallback, counted in every run's metadata.
        U, s, Vh = torch.linalg.svd(A, full_matrices=False)
        require_finite(s, "singular values")
        keep = s > cutoff * s.max()
        self._factor = ("svd", U[:, keep], Vh[keep].T / s[keep])
        self.stats["svd_fallbacks"] += 1
