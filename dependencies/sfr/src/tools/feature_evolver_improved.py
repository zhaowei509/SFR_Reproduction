import torch
from torch import nn

from .feature_evolver import FeaturePoolEvolver
# Old fixed import kept for quick rollback:
# from .omp import orthogonal_matching_pursuit
from ..models.model import DNN, PeriodicDNN


class ImprovedFeaturePoolEvolver(FeaturePoolEvolver):
    """
    Improved OMP-based feature evolution for SDTM.

    Compared with the MVP version, this variant adds:
    - periodic or loss-threshold refresh
    - mixed mutation (local / shock / global)
    - weighted parent sampling among elites

    The core selector is still OMP, so OMP remains the main contribution.
    """

    def __init__(self, config=None):
        super().__init__(config)
        config = config or {}
        self.mode = str(config.get("version", config.get("mode", "improved"))).lower()
        self.trigger_mode = str(config.get("trigger_mode", "periodic")).lower()
        if self.trigger_mode in {"adaptive_like", "adaptive"}:
            self.trigger_mode = "periodic"
        self.loss_threshold = float(config.get("loss_threshold", 1e-8))
        self.min_refresh_gap = int(
            config.get("min_refresh_gap", max(1, self.trigger_period // 2))
        )
        self.elite_keep_ratio = float(config.get("elite_keep_ratio", 0.5))
        if not 0.0 <= self.elite_keep_ratio <= 1.0:
            raise ValueError("elite_keep_ratio must be in [0, 1]")
        self.local_ratio = float(config.get("local_ratio", 0.5))
        self.shock_ratio = float(config.get("shock_ratio", 0.3))
        self.global_ratio = float(config.get("global_ratio", 0.2))
        self.global_mutation_scale = float(
            config.get("global_mutation_scale", max(self.mutation_scale, 0.1))
        )
        self.shock_multiplier = float(config.get("shock_multiplier", 3.0))
        self.parent_temperature = float(config.get("parent_temperature", 1.0))
        self.loss_boost = float(config.get("loss_boost", 0.5))
        # Optional absolute scale for the "global" offspring distribution.
        # When set, new global features are drawn as N(0, fixed_scale^2)
        # instead of inheriting the current dictionary's spread.  This makes it
        # possible to emulate "reinitialise at a fixed r" (e.g. the uniform
        # U[-20, 20] initialisation has std 20/sqrt(3) = 11.547).
        fixed = config.get("fixed_weight_scale", None)
        self.fixed_weight_scale = None if fixed is None else float(fixed)
        fixed_b = config.get("fixed_bias_scale", None)
        self.fixed_bias_scale = None if fixed_b is None else float(fixed_b)
        self._last_refresh_step = -10**9
        self._last_refresh_loss = None

    def __repr__(self):
        return (
            "ImprovedFeaturePoolEvolver("
            f"enabled={self.enabled}, "
            f"trigger_mode={self.trigger_mode}, "
            f"trigger_period={self.trigger_period}, "
            f"loss_threshold={self.loss_threshold}, "
            f"elite_size={self.elite_size}, "
            f"mutation_scale={self.mutation_scale}, "
            f"bias_mutation_scale={self.bias_mutation_scale})"
        )

    def should_refresh(self, step: int, current_loss: float | None = None) -> bool:
        if not self.enabled:
            return False
        if step < max(1, self.start_step):
            return False
        if step - self._last_refresh_step < max(1, self.min_refresh_gap):
            return False

        periodic_hit = step % max(1, self.trigger_period) == 0
        if self.trigger_mode == "loss_threshold":
            if current_loss is None:
                return False
            return float(current_loss) > self.loss_threshold

        if self.trigger_mode == "periodic":
            return periodic_hit

        raise ValueError(f"unsupported trigger_mode: {self.trigger_mode}")

    def refresh(self, model, A: torch.Tensor, b: torch.Tensor, current_loss=None, step=None):
        hidden_layer, out_layer = self._extract_single_hidden_layer(model)
        hidden_width = out_layer.in_features

        if A.ndim != 2 or b.ndim not in [1, 2]:
            raise ValueError("invalid linear system shapes for feature evolution")
        if b.ndim == 1:
            b = b.unsqueeze(-1)

        has_bias = bool(out_layer.bias is not None and A.size(1) == hidden_width + 1)
        bias_index = hidden_width if has_bias else None
        omp_budget = min(hidden_width, self.elite_size) + (1 if has_bias else 0)
        initial_support = [bias_index] if bias_index is not None else None

        omp_result = self.omp_solver(
            dictionary=A,
            target=b,
            n_nonzero=omp_budget,
            tol=self.omp_tol,
            normalize_columns=self.normalize_columns,
            initial_support=initial_support,
        )

        elite_indices = [idx for idx in omp_result.support if idx < hidden_width]
        if not elite_indices:
            elite_count = min(hidden_width, self.elite_size)
            elite_indices = (
                torch.topk(
                    out_layer.weight.detach().abs().reshape(-1),
                    k=elite_count,
                )
                .indices.cpu()
                .tolist()
            )

        elite_scores = out_layer.weight.detach().abs().reshape(-1)[elite_indices]
        new_weight, new_bias, plan = self._mixed_evolve_hidden_layer(
            hidden_layer=hidden_layer,
            elite_indices=elite_indices,
            elite_scores=elite_scores,
            current_loss=current_loss,
        )
        hidden_layer.weight.data.copy_(new_weight)
        if hidden_layer.bias is not None and new_bias is not None:
            hidden_layer.bias.data.copy_(new_bias)

        self._reset_output_layer(out_layer)
        model.jacobian = None
        if hasattr(model, "x"):
            delattr(model, "x")

        self._last_refresh_step = int(step) if step is not None else self._last_refresh_step
        self._last_refresh_loss = float(current_loss) if current_loss is not None else self._last_refresh_loss

        report = {
            "step": step,
            "current_loss": current_loss,
            "pre_refresh_loss": current_loss,
            "elite_indices": elite_indices,
            "elite_count": len(elite_indices),
            "omp_support": omp_result.support,
            "omp_residual_norm": omp_result.residual_norm,
            "hidden_width": hidden_width,
            "trigger_mode": self.trigger_mode,
            "mutation_plan": plan,
        }
        return report

    def _mixed_evolve_hidden_layer(
        self,
        hidden_layer: nn.Linear,
        elite_indices: list[int],
        elite_scores: torch.Tensor,
        current_loss=None,
    ):
        old_weight = hidden_layer.weight.detach().clone()
        old_bias = (
            hidden_layer.bias.detach().clone()
            if hidden_layer.bias is not None
            else None
        )

        total_features = old_weight.size(0)
        elite_count = min(len(elite_indices), total_features)
        if elite_count <= 0:
            raise ValueError("no elite features available for improved evolution")

        elite_weight = old_weight[elite_indices[:elite_count]].clone()
        elite_bias = old_bias[elite_indices[:elite_count]].clone() if old_bias is not None else None

        exact_keep_count = min(
            elite_count,
            max(0, int(round(elite_count * self.elite_keep_ratio))),
        )
        remain_count = total_features - exact_keep_count

        new_weight = old_weight.clone()
        new_weight[:exact_keep_count] = elite_weight[:exact_keep_count]
        if old_bias is not None:
            new_bias = old_bias.clone()
            if elite_bias is not None:
                new_bias[:exact_keep_count] = elite_bias[:exact_keep_count]
        else:
            new_bias = None

        if remain_count <= 0:
            plan = {
                "exact_keep": exact_keep_count,
                "local": 0,
                "shock": 0,
                "global": 0,
            }
            return new_weight, new_bias, plan

        probs = elite_scores.detach().abs().reshape(-1)
        probs = probs.float()
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        total_prob = torch.sum(probs)
        if (not torch.isfinite(total_prob)) or total_prob <= 0:
            probs = torch.ones_like(probs)
        probs = probs.pow(max(self.parent_temperature, 1e-6))
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        total_prob = torch.sum(probs)
        if (not torch.isfinite(total_prob)) or total_prob <= 0:
            probs = torch.ones_like(probs)
            total_prob = torch.sum(probs)
        probs = probs / total_prob

        local_count = int(round(remain_count * self.local_ratio))
        shock_count = int(round(remain_count * self.shock_ratio))
        global_count = remain_count - local_count - shock_count
        if global_count < 0:
            global_count = 0
            shock_count = max(0, remain_count - local_count)
        if local_count + shock_count + global_count != remain_count:
            global_count = remain_count - local_count - shock_count

        write_pos = exact_keep_count

        if local_count > 0:
            local_w, local_b = self._sample_offspring(
                elite_weight,
                elite_bias,
                probs,
                local_count,
                mode="local",
                current_loss=current_loss,
                old_weight=old_weight,
                old_bias=old_bias,
            )
            new_weight[write_pos : write_pos + local_count] = local_w
            if new_bias is not None and local_b is not None:
                new_bias[write_pos : write_pos + local_count] = local_b
            write_pos += local_count

        if shock_count > 0:
            shock_w, shock_b = self._sample_offspring(
                elite_weight,
                elite_bias,
                probs,
                shock_count,
                mode="shock",
                current_loss=current_loss,
                old_weight=old_weight,
                old_bias=old_bias,
            )
            new_weight[write_pos : write_pos + shock_count] = shock_w
            if new_bias is not None and shock_b is not None:
                new_bias[write_pos : write_pos + shock_count] = shock_b
            write_pos += shock_count

        if global_count > 0:
            global_w, global_b = self._sample_offspring(
                elite_weight,
                elite_bias,
                probs,
                global_count,
                mode="global",
                current_loss=current_loss,
                old_weight=old_weight,
                old_bias=old_bias,
            )
            new_weight[write_pos : write_pos + global_count] = global_w
            if new_bias is not None and global_b is not None:
                new_bias[write_pos : write_pos + global_count] = global_b

        plan = {
            "exact_keep": exact_keep_count,
            "local": local_count,
            "shock": shock_count,
            "global": global_count,
        }
        return new_weight, new_bias, plan

    def _sample_offspring(
        self,
        elite_weight: torch.Tensor,
        elite_bias: torch.Tensor | None,
        probs: torch.Tensor,
        count: int,
        mode: str,
        current_loss=None,
        old_weight: torch.Tensor | None = None,
        old_bias: torch.Tensor | None = None,
    ):
        device = elite_weight.device
        if probs.numel() == 0:
            raise ValueError("no elite probabilities available for parent sampling")
        sample_probs = torch.nan_to_num(
            probs.detach().clone(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)
        total_prob = torch.sum(sample_probs)
        if (not torch.isfinite(total_prob)) or total_prob <= 0:
            sample_probs = torch.ones_like(sample_probs) / sample_probs.numel()
        else:
            sample_probs = sample_probs / total_prob

        parent_index = torch.multinomial(sample_probs, count, replacement=True)
        parent_weight = elite_weight[parent_index]
        parent_bias = elite_bias[parent_index] if elite_bias is not None else None

        if mode == "local":
            weight_scale = self._weight_scale(elite_weight, old_weight if old_weight is not None else elite_weight)
            noise_weight = torch.randn_like(parent_weight) * weight_scale.unsqueeze(0)
            offspring_weight = parent_weight + noise_weight

            if parent_bias is not None and old_bias is not None:
                bias_scale = self._bias_scale(elite_bias, old_bias)
                noise_bias = torch.randn_like(parent_bias) * bias_scale
                offspring_bias = parent_bias + noise_bias
            else:
                offspring_bias = None

        elif mode == "shock":
            weight_scale = self._weight_scale(elite_weight, old_weight if old_weight is not None else elite_weight)
            boost = 1.0
            if current_loss is not None and self._last_refresh_loss is not None:
                denom = max(float(self._last_refresh_loss), 1e-12)
                loss_ratio = float(current_loss) / denom
                boost += self.loss_boost * max(0.0, loss_ratio - 1.0)
            shock_scale = weight_scale * (self.shock_multiplier * boost)
            noise_weight = torch.randn_like(parent_weight) * shock_scale.unsqueeze(0)
            offspring_weight = parent_weight + noise_weight

            if parent_bias is not None and old_bias is not None:
                bias_scale = self._bias_scale(elite_bias, old_bias)
                shock_bias_scale = bias_scale * (self.shock_multiplier * boost)
                noise_bias = torch.randn_like(parent_bias) * shock_bias_scale
                offspring_bias = parent_bias + noise_bias
            else:
                offspring_bias = None

        elif mode == "global":
            global_weight_scale = self._global_weight_scale(old_weight if old_weight is not None else elite_weight)
            offspring_weight = torch.randn_like(parent_weight) * global_weight_scale.unsqueeze(0)

            if parent_bias is not None and old_bias is not None:
                global_bias_scale = self._global_bias_scale(old_bias)
                offspring_bias = torch.randn_like(parent_bias) * global_bias_scale
            else:
                offspring_bias = None
        else:
            raise ValueError(f"unsupported mutation mode: {mode}")

        return offspring_weight.to(device), offspring_bias.to(device) if offspring_bias is not None else None

    def _global_weight_scale(self, old_weight: torch.Tensor):
        global_std = torch.std(old_weight, dim=0, unbiased=False).clamp_min(self.min_noise_scale)
        return global_std * self.global_mutation_scale

    def _global_bias_scale(self, old_bias: torch.Tensor):
        global_std = torch.std(old_bias, unbiased=False).item()
        scale = max(global_std, self.min_noise_scale)
        return scale * self.global_mutation_scale
