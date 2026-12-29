import torch
from dataclasses import dataclass
from .linear_solve import require_finite


@dataclass
class OMPResult:
    support: list[int]
    coefficients: torch.Tensor
    residual: torch.Tensor
    residual_norm: float


def _append_qr_column(
    dictionary: torch.Tensor,
    idx: int,
    Q: torch.Tensor,
    R: torch.Tensor,
    eps: float,
):
    column = dictionary[:, idx : idx + 1]
    if Q.numel() == 0:
        diag = torch.linalg.norm(column)
        if float(diag.item()) <= eps:
            return Q, R, False
        return column / diag, diag.reshape(1, 1), True

    proj = Q.transpose(0, 1) @ column
    orth = column - Q @ proj
    # A second pass avoids loss of orthogonality in coherent feature pools.
    correction = Q.transpose(0, 1) @ orth
    orth = orth - Q @ correction
    proj = proj + correction
    diag = torch.linalg.norm(orth)
    if float(diag.item()) <= eps * max(1.0, float(torch.linalg.norm(column).item())):
        return Q, R, False

    q_new = orth / diag
    k = Q.size(1)
    Q_new = torch.cat([Q, q_new], dim=1)
    R_new = dictionary.new_zeros((k + 1, k + 1))
    R_new[:k, :k] = R
    R_new[:k, k : k + 1] = proj
    R_new[k, k] = diag
    return Q_new, R_new, True


def _solve_qr(dictionary, target, support, Q, R):
    if not support:
        residual = target.clone()
        return target.new_zeros((0, 1)), residual

    rhs = Q.transpose(0, 1) @ target
    coefficients = torch.linalg.solve_triangular(R, rhs, upper=True)
    residual = target - dictionary[:, support] @ coefficients
    return coefficients, residual


def orthogonal_matching_pursuit(
    dictionary: torch.Tensor,
    target: torch.Tensor,
    n_nonzero: int,
    tol: float | None = None,
    normalize_columns: bool = True,
    initial_support: list[int] | None = None,
) -> OMPResult:
    if dictionary.ndim != 2:
        raise ValueError("dictionary must be a matrix")
    require_finite(dictionary, "OMP dictionary")
    require_finite(target, "OMP target")

    if target.ndim == 1:
        target = target.unsqueeze(-1)
    elif target.ndim != 2 or target.size(-1) != 1:
        raise ValueError("target must have shape (n_samples,) or (n_samples, 1)")

    n_rows, n_cols = dictionary.shape
    if target.size(0) != n_rows:
        raise ValueError("dictionary and target row counts do not match")

    if n_nonzero <= 0:
        residual = target.clone()
        coefficients = target.new_zeros((n_cols, 1))
        return OMPResult([], coefficients, residual, torch.linalg.norm(residual).item())

    eps = torch.finfo(dictionary.dtype).eps
    n_nonzero = min(int(n_nonzero), n_cols)
    column_norms = torch.linalg.norm(dictionary, dim=0).clamp_min(eps)

    selected = torch.zeros(n_cols, dtype=torch.bool, device=dictionary.device)
    support: list[int] = []
    Q = target.new_zeros((n_rows, 0))
    R = target.new_zeros((0, 0))

    if initial_support is not None:
        for idx in initial_support:
            idx = int(idx)
            if idx < 0 or idx >= n_cols:
                raise IndexError(f"initial support index {idx} out of range")
            if selected[idx]:
                continue
            selected[idx] = True
            Q_try, R_try, ok = _append_qr_column(dictionary, idx, Q, R, eps)
            if ok:
                Q, R = Q_try, R_try
                support.append(idx)

    local_coef, residual = _solve_qr(dictionary, target, support, Q, R)
    if tol is not None and torch.linalg.norm(residual).item() <= tol:
        coefficients = target.new_zeros((n_cols, 1))
        if support:
            coefficients[support] = local_coef
        return OMPResult(
            support=support,
            coefficients=coefficients,
            residual=residual,
            residual_norm=torch.linalg.norm(residual).item(),
        )

    while len(support) < n_nonzero:
        correlations = torch.abs(dictionary.transpose(0, 1) @ residual).squeeze(-1)
        if normalize_columns:
            correlations = correlations / column_norms
        correlations[selected] = -torch.inf

        value, index = torch.max(correlations, dim=0)
        if not torch.isfinite(value) or float(value.item()) <= eps:
            break

        idx = int(index.item())
        selected[idx] = True
        Q_try, R_try, ok = _append_qr_column(dictionary, idx, Q, R, eps)
        if not ok:
            continue

        Q, R = Q_try, R_try
        support.append(idx)
        local_coef, residual = _solve_qr(dictionary, target, support, Q, R)

        if tol is not None and torch.linalg.norm(residual).item() <= tol:
            break

    coefficients = target.new_zeros((n_cols, 1))
    if support:
        coefficients[support] = local_coef

    require_finite(coefficients, "OMP coefficients")
    require_finite(residual, "OMP residual")

    return OMPResult(
        support=support,
        coefficients=coefficients,
        residual=residual,
        residual_norm=torch.linalg.norm(residual).item(),
    )
