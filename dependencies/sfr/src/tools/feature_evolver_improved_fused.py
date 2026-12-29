import importlib

import torch

from .feature_evolver_improved import ImprovedFeaturePoolEvolver


class ImprovedFeaturePoolEvolverFused(ImprovedFeaturePoolEvolver):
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

    def _global_weight_scale(self, old_weight):
        if self.fixed_weight_scale is not None:
            return torch.full(
                (old_weight.size(1),),
                float(self.fixed_weight_scale),
                device=old_weight.device,
                dtype=old_weight.dtype,
            )
        return super()._global_weight_scale(old_weight)

    def _global_bias_scale(self, old_bias):
        if self.fixed_bias_scale is not None:
            return torch.tensor(
                float(self.fixed_bias_scale), device=old_bias.device, dtype=old_bias.dtype
            )
        return super()._global_bias_scale(old_bias)

    def _mixed_evolve_hidden_layer(
        self,
        hidden_layer,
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
            raise ValueError("no elite features available for fused evolution")

        elite_index_tensor = torch.tensor(
            elite_indices[:elite_count],
            device=old_weight.device,
            dtype=torch.long,
        )
        elite_weight = old_weight.index_select(0, elite_index_tensor)
        elite_bias = (
            old_bias.index_select(0, elite_index_tensor)
            if old_bias is not None
            else None
        )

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

        probs = elite_scores.detach().abs().reshape(-1).float()
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        if float(torch.sum(probs).item()) <= 0:
            probs = torch.ones_like(probs)
        probs = probs.pow(max(self.parent_temperature, 1e-6))
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        if float(torch.sum(probs).item()) <= 0:
            probs = torch.ones_like(probs)
        probs = probs / torch.sum(probs)

        local_count = int(round(remain_count * self.local_ratio))
        shock_count = int(round(remain_count * self.shock_ratio))
        global_count = remain_count - local_count - shock_count
        if global_count < 0:
            global_count = 0
            shock_count = max(0, remain_count - local_count)
        if local_count + shock_count + global_count != remain_count:
            global_count = remain_count - local_count - shock_count

        write_pos = exact_keep_count
        weight_scale = self._weight_scale(elite_weight, old_weight).unsqueeze(0)
        bias_scale = None
        if elite_bias is not None and old_bias is not None:
            bias_scale = self._bias_scale(elite_bias, old_bias)

        if local_count + shock_count > 0:
            sampled_parents = torch.multinomial(
                probs,
                local_count + shock_count,
                replacement=True,
            )
            sampled_weight = elite_weight.index_select(0, sampled_parents)
            sampled_bias = (
                elite_bias.index_select(0, sampled_parents)
                if elite_bias is not None
                else None
            )

            if local_count > 0:
                local_weight = sampled_weight[:local_count]
                local_noise = torch.randn_like(local_weight) * weight_scale
                new_weight[write_pos : write_pos + local_count] = local_weight + local_noise
                if new_bias is not None and sampled_bias is not None and bias_scale is not None:
                    local_bias = sampled_bias[:local_count]
                    local_bias_noise = torch.randn_like(local_bias) * bias_scale
                    new_bias[write_pos : write_pos + local_count] = local_bias + local_bias_noise
                write_pos += local_count

            if shock_count > 0:
                shock_weight = sampled_weight[local_count : local_count + shock_count]
                boost = 1.0
                if current_loss is not None and self._last_refresh_loss is not None:
                    denom = max(float(self._last_refresh_loss), 1e-12)
                    loss_ratio = float(current_loss) / denom
                    boost += self.loss_boost * max(0.0, loss_ratio - 1.0)
                shock_scale = weight_scale * (self.shock_multiplier * boost)
                shock_noise = torch.randn_like(shock_weight) * shock_scale
                new_weight[write_pos : write_pos + shock_count] = shock_weight + shock_noise
                if new_bias is not None and sampled_bias is not None and bias_scale is not None:
                    shock_bias = sampled_bias[local_count : local_count + shock_count]
                    shock_bias_scale = bias_scale * (self.shock_multiplier * boost)
                    shock_bias_noise = torch.randn_like(shock_bias) * shock_bias_scale
                    new_bias[write_pos : write_pos + shock_count] = shock_bias + shock_bias_noise
                write_pos += shock_count

        if global_count > 0:
            global_weight_scale = self._global_weight_scale(old_weight).unsqueeze(0)
            global_noise = torch.randn(
                global_count,
                old_weight.size(1),
                device=old_weight.device,
                dtype=old_weight.dtype,
            )
            new_weight[write_pos : write_pos + global_count] = global_noise * global_weight_scale
            if new_bias is not None and old_bias is not None:
                global_bias_scale = self._global_bias_scale(old_bias)
                global_bias_noise = torch.randn(
                    global_count,
                    device=old_bias.device,
                    dtype=old_bias.dtype,
                )
                new_bias[write_pos : write_pos + global_count] = global_bias_noise * global_bias_scale

        plan = {
            "exact_keep": exact_keep_count,
            "local": local_count,
            "shock": shock_count,
            "global": global_count,
        }
        return new_weight, new_bias, plan
