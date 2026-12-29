import torch

from .jacobi import generate_A as generate_A_generic
from ..models.model import DNN, PeriodicDNN
from ..core.pinn.pde.pde import DirichletBC, PeriodicBC, get_periodic
from ..core.sdtm.pde.loss import SuperviseLoss
from .linear_solve import tensor_stamp


def _extract_hidden_and_outlayer(model):
    if isinstance(model, PeriodicDNN):
        return model.ffn, model.nets.nets, model.nets.outlayer
    if isinstance(model, DNN):
        return None, model.nets, model.outlayer
    raise TypeError(f"unsupported model type for structured Jacobian: {type(model)}")


def _hidden_features(model, data):
    frontend, hidden_stack, _ = _extract_hidden_and_outlayer(model)
    if frontend is not None:
        data = frontend(data)
    return hidden_stack(data)


def _output_matrix_from_hidden(hidden, has_bias):
    if has_bias:
        ones = torch.ones(
            hidden.size(0),
            1,
            device=hidden.device,
            dtype=hidden.dtype,
        )
        return torch.cat([hidden, ones], dim=1)
    return hidden


def _supports_structured_jacobian(model, loss_fn):
    try:
        _, _, out_layer = _extract_hidden_and_outlayer(model)
    except TypeError:
        return False

    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        return False
    if out_layer.weight.shape[0] != 1:
        return False
    if {id(p) for p in params} != {id(p) for p in out_layer.parameters()}:
        return False

    expected_numel = out_layer.weight.numel()
    if out_layer.bias is not None:
        expected_numel += out_layer.bias.numel()
    if sum(param.numel() for param in params) != expected_numel:
        return False

    # Only value fitting with labels independent of the current output is linear
    # with this matrix. GradLoss and implicit residuals require their own Jacobian.
    if type(loss_fn) is not SuperviseLoss:
        return False
    if not str(getattr(loss_fn.pde, "spatial_dis", "")).startswith("ex"):
        return False

    bc = loss_fn.bcs.get("bc")
    if bc is None:
        return True
    if isinstance(bc, DirichletBC):
        return True
    if isinstance(bc, PeriodicBC) and int(getattr(bc, "smooth", 0)) == 0:
        return True
    return False


def _assemble_structured_matrix(input_data, model, loss_fn):
    _, _, out_layer = _extract_hidden_and_outlayer(model)
    has_bias = out_layer.bias is not None
    rows = []

    scale_in = float(loss_fn.scale[0]) if hasattr(loss_fn, "scale") else 1.0
    hidden_in = _hidden_features(model, input_data["in"])
    rows.append(_output_matrix_from_hidden(hidden_in, has_bias) * scale_in)

    bc = loss_fn.bcs.get("bc")
    if bc is not None:
        scale_bc = float(loss_fn.scale[1]) if hasattr(loss_fn, "scale") else 1.0
        bc_data = input_data["bc"]
        if isinstance(bc, DirichletBC):
            hidden_bc = _hidden_features(model, bc_data)
            rows.append(_output_matrix_from_hidden(hidden_bc, has_bias) * scale_bc)
        elif isinstance(bc, PeriodicBC):
            periodic_x = get_periodic(
                bc_data,
                periodic_dim=int(getattr(bc, "periodic_dim", 0)),
                periodic_value=getattr(bc, "periodic_value", [-1, 1]),
            )
            hidden_left = _hidden_features(model, bc_data)
            hidden_right = _hidden_features(model, periodic_x)
            diff_hidden = hidden_left - hidden_right
            if has_bias:
                zeros = torch.zeros(
                    diff_hidden.size(0),
                    1,
                    device=diff_hidden.device,
                    dtype=diff_hidden.dtype,
                )
                diff_hidden = torch.cat([diff_hidden, zeros], dim=1)
            rows.append(diff_hidden * scale_bc)
        else:
            raise TypeError(f"unsupported BC type for structured Jacobian: {type(bc)}")

    return torch.cat(rows, dim=0)


def generate_A(input_data, model, loss_fn):
    if not _supports_structured_jacobian(model, loss_fn):
        model.jacobian = None
        return generate_A_generic(input_data, model, loss_fn)
    _, _, out = _extract_hidden_and_outlayer(model)
    out_ids = {id(p) for p in out.parameters()}
    bc = loss_fn.bcs.get("bc")
    point_key = tuple((k, tensor_stamp(v)) for k, v in sorted(input_data.items()))
    key = (tuple(tensor_stamp(p) for p in model.parameters() if id(p) not in out_ids),
           point_key, tuple(float(s) for s in loss_fn.scale), id(loss_fn), id(bc),
           repr(getattr(bc, "periodic_value", None)), getattr(bc, "periodic_dim", None))
    if getattr(model, "_structured_point_key", None) != point_key:
        loss_fn.remove_label_cache()
    if model.jacobian is None or getattr(model, "_structured_key", None) != key:
        with torch.no_grad():
            model.jacobian = _assemble_structured_matrix(input_data, model, loss_fn).detach()
        model._structured_key = key
        model._structured_point_key = point_key
    A = model.jacobian
    params = [param for param in model.parameters() if param.requires_grad]
    theta = torch.cat([param.view(-1, 1) for param in params], dim=0)
    pde = loss_fn(input_data, model, return_loss=False)
    b = A @ theta - pde.view(-1, 1)
    model.x = input_data
    return A, b
