import hashlib
def fingerprint(model, include_output=True):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if include_output or 'outlayer' not in name:
            h.update(name.encode());h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()
