from collections import deque
import re

from .trainset import Trainer as BaseTrainer
from ...tools.feature_evolver import FeaturePoolEvolver
from ...tools.feature_evolver_improved_fused import ImprovedFeaturePoolEvolverFused
from ...tools.jacobi_outlayer_optimized import generate_A as generate_A_optimized


class OptimizedTrainer(BaseTrainer):
    def __init__(self, *args, **kwargs):
        adapt_kw = kwargs.get("adapt_kw", {})
        omp_kw = adapt_kw.get("omp", {})
        kwargs.setdefault("solver_kw", {"cache": True})
        super().__init__(*args, **kwargs)
        evolver_mode = str(omp_kw.get("version", omp_kw.get("mode", "mvp"))).lower()
        if evolver_mode in {"improved", "v2", "enhanced", "optimized"}:
            self.feature_evolver = ImprovedFeaturePoolEvolverFused(omp_kw)
        else:
            self.feature_evolver = FeaturePoolEvolver(omp_kw)

        history_window = int(omp_kw.get("history_window", self._infer_history_window()))
        self.history_window = max(1, history_window)
        self.models = deque(maxlen=self.history_window)

    def _infer_history_window(self):
        stepper = str(getattr(self.pde.stepper, "method", "")).lower()
        if re.fullmatch(r"bdf4-\d{1}", stepper):
            return 4
        if re.fullmatch(r"bdf2-\d{1}", stepper):
            return 2
        return 1

    def update_model(self):
        self.models.append(self.model.clone())

    def gen_CoefMatrix(self, loss_fn=None, model=None, **kwargs):
        if model is None:
            model = self.model
        if loss_fn is None:
            loss_fn = self.loss_fn
        return generate_A_optimized(self.traindata.data, model, loss_fn)
