"""Experimental completion rules and telemetry; production defaults are unchanged."""
import math
import time
import torch
from .feature_evolver_improved_fused import ImprovedFeaturePoolEvolverFused
from .linear_solve import require_finite


def gaussian_from_elites(theta, count):
    """N(mu, C.T C/k), jointly over weights and bias, without a scale knob.

    Sampling in elite coordinates avoids a covariance square root, jitter,
    smoothing coefficient or variance floor. Degeneracy is retained and reported.
    """
    if theta.ndim != 2 or theta.shape[0] < 1 or count < 0:
        raise ValueError("expected a nonempty elite matrix and count>=0")
    mean = theta.mean(dim=0, keepdim=True)
    centered = theta - mean
    z = torch.randn(count, theta.shape[0], dtype=theta.dtype, device=theta.device)
    values = mean + (z @ centered) / math.sqrt(theta.shape[0])
    require_finite(values, "elite Gaussian offspring")
    return values


class RobustnessEvolver(ImprovedFeaturePoolEvolverFused):
    def __init__(self, config, rule="original"):
        cfg = dict(config)
        if rule not in ("original", "single", "moments"):
            raise ValueError("unknown completion rule")
        if rule == "single":
            cfg.update(local_ratio=1., shock_ratio=0., global_ratio=0.)
        super().__init__(cfg)
        self.rule = rule

    def _mixed_evolve_hidden_layer(self, hidden_layer, elite_indices, elite_scores,
                                  current_loss=None):
        if self.rule != "moments":
            return super()._mixed_evolve_hidden_layer(
                hidden_layer, elite_indices, elite_scores, current_loss)
        weight = hidden_layer.weight.detach()
        indices = torch.as_tensor(elite_indices, device=weight.device, dtype=torch.long)
        elite_w = weight.index_select(0, indices)
        elite_b = (hidden_layer.bias.detach().index_select(0, indices)
                   if hidden_layer.bias is not None else None)
        theta = torch.cat([elite_w, elite_b[:, None]], dim=1) if elite_b is not None else elite_w
        keep = min(len(indices), max(0, round(len(indices)*self.elite_keep_ratio)))
        count = weight.shape[0]-keep
        new_theta = torch.cat([theta[:keep], gaussian_from_elites(theta, count)], dim=0)
        return (new_theta[:, :weight.shape[1]].clone(),
                new_theta[:, -1].clone() if elite_b is not None else None,
                dict(exact_keep=keep, local=0, shock=0, **{"global": 0}, moments=count))

    def refresh(self, model, A, b, current_loss=None, step=None):
        if A.device.type == "cuda": torch.cuda.synchronize(A.device)
        start = time.perf_counter()
        report = super().refresh(model, A, b, current_loss=current_loss, step=step)
        if A.device.type == "cuda": torch.cuda.synchronize(A.device)
        hidden, _ = self._extract_single_hidden_layer(model)
        w = hidden.weight.detach()
        report.update(completion_rule=self.rule,
            selection_and_completion_s=time.perf_counter()-start,
            effective_weight_rms=float(w.square().sum(dim=1).mean().sqrt()),
            weight_std=float(w.std(unbiased=False)),
            weight_norm_p95=float(torch.quantile(w.norm(dim=1), .95)),
            bias_std=float(hidden.bias.detach().std(unbiased=False)) if hidden.bias is not None else None)
        return report
