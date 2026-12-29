"""Bounded value/derivative cache for scalar one-hidden-layer periodic tanh RFs."""
from collections import deque
import torch
from ..models.model import PeriodicDNN
from .linear_solve import tensor_stamp, require_finite


class SpatialFeatureCache1D:
    def __init__(self, max_grids=2):
        self.max_grids = int(max_grids)
        if self.max_grids < 1:
            raise ValueError("max_grids must be positive")
        self.grids = deque(maxlen=self.max_grids)
        self.signature = None
        self.parameters = None
        self.stats = dict(builds=0, hits=0, dictionary_invalidations=0)

    def matrices(self, model, x):
        if not isinstance(model, PeriodicDNN) or model.ffn.dim != 1:
            raise TypeError("requires one-dimensional PeriodicDNN")
        stack, out = model.nets.nets, model.nets.outlayer
        if (len(stack) != 2 or not isinstance(stack[0], torch.nn.Linear)
                or not isinstance(stack[1], torch.nn.Tanh) or out.out_features != 1
                or model.ffn.lin.bias is not None):
            raise TypeError("requires one hidden tanh layer and scalar output")
        if x.ndim != 2 or x.shape[1] != 1:
            raise ValueError("expected x=(m,1)")
        source = [model.ffn.lin.weight, *stack[0].parameters()]
        signature = tuple(tensor_stamp(p) for p in source) + (out.bias is not None,)
        # Data equality also catches legacy .data.copy_ writes, which bypass
        # PyTorch's tensor version counter. Output coefficient changes are free.
        changed = signature != self.signature or self.parameters is None
        if not changed:
            changed = any(not torch.equal(p.detach(), old) for p,old in zip(source,self.parameters))
        if changed:
            if self.signature is not None:
                self.stats["dictionary_invalidations"] += 1
            self.signature = signature
            self.parameters = [p.detach().clone() for p in source]
            self.grids.clear()
        with torch.no_grad():
            for points, values in self.grids:
                if (points.shape == x.shape and points.device == x.device
                        and points.dtype == x.dtype and torch.equal(points, x)):
                    self.stats["hits"] += 1
                    return values
            omega = model.ffn.lin.weight.T
            angle = x @ omega
            sn, cs = angle.sin(), angle.cos()
            p = torch.cat((sn,cs),dim=1)
            dp = torch.cat((cs*omega,-sn*omega),dim=1)
            ddp = torch.cat((-sn*omega.square(),-cs*omega.square()),dim=1)
            z = stack[0](p)
            h = z.tanh()
            dz, ddz = dp @ stack[0].weight.T, ddp @ stack[0].weight.T
            slope = 1-h.square()
            dh = slope*dz
            ddh = slope*ddz-2*h*slope*dz.square()
            if out.bias is not None:
                h = torch.cat((h, h.new_ones((len(x),1))),dim=1)
                dh = torch.cat((dh,dh.new_zeros((len(x),1))),dim=1)
                ddh = torch.cat((ddh,ddh.new_zeros((len(x),1))),dim=1)
            for name, value in zip(("Phi","Phi_x","Phi_xx"), (h,dh,ddh)):
                require_finite(value, name)
            values = (h,dh,ddh)
            self.grids.append((x.detach().clone(), values))
            self.stats["builds"] += 1
            return values


def output_coefficients(model):
    out = model.nets.outlayer
    params = [out.weight.reshape(-1,1)]
    if out.bias is not None:
        params.append(out.bias.reshape(-1,1))
    return torch.cat(params).detach()
