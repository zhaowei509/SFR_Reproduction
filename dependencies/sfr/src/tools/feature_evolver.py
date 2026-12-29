import logging
import importlib
import math
import torch
from torch import nn

# Old fixed import kept for quick rollback:
# from .omp import orthogonal_matching_pursuit
from ..models.model import DNN, PeriodicDNN


class FeaturePoolEvolver:
    """
    MVP feature evolution module for single-hidden-layer DNNs used by SDTM.

    The current implementation targets `DNN` and `PeriodicDNN` models whose
    trainable parameters during SDTM are exactly the output-layer weights/biases.
    OMP therefore acts on the current linearized SDTM system columns, then the
    selected hidden features are preserved and the remaining features are filled
    by local perturbations around those elites.
    """

    def __init__(self, config=None):
        config = config or {}
        self.enabled = bool(config.get("enabled", False))
        self.trigger_period = int(config.get("trigger_period", 100))
        self.start_step = int(config.get("start_step", self.trigger_period))
        self.elite_size = int(config.get("elite_size", 200))
        self.omp_tol = config.get("omp_tol", None)
        self.omp_backend = str(config.get("backend", config.get("solver", "torch"))).lower()
        self.normalize_columns = bool(config.get("normalize_columns", True))
        self.mutation_scale = float(config.get("mutation_scale", 0.05))
        self.bias_mutation_scale = float(
            config.get("bias_mutation_scale", self.mutation_scale)
        )
        self.min_noise_scale = float(config.get("min_noise_scale", 1e-3))
        self.omp_solver = self._load_omp_solver()

    def __repr__(self):
        return (
            "FeaturePoolEvolver("
            f"enabled={self.enabled}, "
            f"omp_backend={self.omp_backend}, "
            f"trigger_period={self.trigger_period}, "
            f"elite_size={self.elite_size}, "
            f"mutation_scale={self.mutation_scale}, "
            f"bias_mutation_scale={self.bias_mutation_scale})"
        )

    def _load_omp_solver(self):
        if self.omp_backend in {"torch", "default", "base"}:
            module_name = ".omp"
        elif self.omp_backend in {"cholesky", "gram", "omp_cholesky", "omp_gram"}:
            module_name = ".omp_cholesky"
        elif self.omp_backend in {"qr", "omp_qr", "qr_incremental"}:
            module_name = ".omp_qr"
        else:
            raise ValueError(f"unsupported OMP backend: {self.omp_backend}")

        module = importlib.import_module(module_name, package=__package__)
        return module.orthogonal_matching_pursuit

    def should_refresh(self, step: int, current_loss: float | None = None) -> bool:
        if not self.enabled:
            return False
        if step < max(1, self.start_step):
            return False
        return step % self.trigger_period == 0

    def refresh(
        self,
        model,
        A: torch.Tensor,
        b: torch.Tensor,
        current_loss=None,
        step=None,
    ):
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

        self._evolve_hidden_layer(hidden_layer, elite_indices)
        self._reset_output_layer(out_layer)
        model.jacobian = None
        if hasattr(model, "x"):
            delattr(model, "x")

        report = {
            "step": None,
            "elite_indices": elite_indices,
            "elite_count": len(elite_indices),
            "omp_support": omp_result.support,
            "omp_residual_norm": omp_result.residual_norm,
            "hidden_width": hidden_width,
        }
        return report

    def _extract_single_hidden_layer(self, model):
        if isinstance(model, PeriodicDNN):
            inner_model = model.nets
        elif isinstance(model, DNN):
            inner_model = model
        else:
            raise TypeError(
                f"Feature evolution only supports DNN/PeriodicDNN in MVP, got {type(model)}"
            )

        if len(inner_model.nets) != 2:
            raise ValueError(
                "MVP feature evolution expects a single hidden linear layer plus activation"
            )

        hidden_layer = inner_model.nets[0]
        out_layer = inner_model.outlayer
        if not isinstance(hidden_layer, nn.Linear) or not isinstance(out_layer, nn.Linear):
            raise TypeError("unexpected layer structure for MVP feature evolution")
        return hidden_layer, out_layer

    def _evolve_hidden_layer(self, hidden_layer: nn.Linear, elite_indices: list[int]):
        old_weight = hidden_layer.weight.detach().clone()
        old_bias = (
            hidden_layer.bias.detach().clone()
            if hidden_layer.bias is not None
            else None
        )

        total_features = old_weight.size(0)
        elite_count = min(len(elite_indices), total_features)
        elite_weight = old_weight[elite_indices[:elite_count]].clone()
        elite_bias = old_bias[elite_indices[:elite_count]].clone() if old_bias is not None else None

        new_weight = old_weight.clone()
        if old_bias is not None:
            new_bias = old_bias.clone()
        else:
            new_bias = None

        new_weight[:elite_count] = elite_weight
        if new_bias is not None and elite_bias is not None:
            new_bias[:elite_count] = elite_bias

        if elite_count < total_features:
            num_new = total_features - elite_count
            parent_index = torch.randint(
                elite_count,
                (num_new,),
                device=old_weight.device,
            )
            parent_weight = elite_weight[parent_index]
            weight_scale = self._weight_scale(elite_weight, old_weight)
            noise_weight = torch.randn_like(parent_weight) * weight_scale.unsqueeze(0)
            new_weight[elite_count:] = parent_weight + noise_weight

            if new_bias is not None and elite_bias is not None:
                parent_bias = elite_bias[parent_index]
                bias_scale = self._bias_scale(elite_bias, old_bias)
                noise_bias = torch.randn_like(parent_bias) * bias_scale
                new_bias[elite_count:] = parent_bias + noise_bias

        hidden_layer.weight.data.copy_(new_weight)
        if hidden_layer.bias is not None and new_bias is not None:
            hidden_layer.bias.data.copy_(new_bias)

    def _weight_scale(self, elite_weight: torch.Tensor, old_weight: torch.Tensor):
        global_std = torch.std(old_weight, dim=0, unbiased=False).clamp_min(
            self.min_noise_scale
        )
        elite_std = torch.std(elite_weight, dim=0, unbiased=False)
        scale = torch.where(elite_std > 0, elite_std, global_std)
        return scale * self.mutation_scale

    def _bias_scale(self, elite_bias: torch.Tensor, old_bias: torch.Tensor | None):
        elite_std = torch.std(elite_bias, unbiased=False).item()
        if old_bias is not None:
            global_std = torch.std(old_bias, unbiased=False).item()
        else:
            global_std = 1.0
        scale = max(elite_std, global_std, self.min_noise_scale)
        return scale * self.bias_mutation_scale

    def _reset_output_layer(self, out_layer: nn.Linear):
        out_layer.weight.data.zero_()
        if out_layer.bias is not None:
            out_layer.bias.data.zero_()
