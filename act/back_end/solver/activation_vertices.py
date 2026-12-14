"""Propose concrete top-1 witnesses from affine pieces of a classifier.

Each rival defines one linear objective after fixing the current ReLU and
pooling phases. Its optimum over the input box gives a new vertex. The
vertex may leave that piece, so only the original network can validate it.
This search supplies no bounds or pruning decisions.
"""
from time import monotonic

import torch

from act.front_end.specs import OutKind


def activation_vertices(model, wrapped, deadline, *, max_patterns=16):
    """Traverse affine pieces in parallel over rival and complementary vertices."""
    spec, box = wrapped.output_spec.spec, wrapped.input_spec.spec
    if spec.kind != OutKind.TOP1_ROBUST or spec.y_true is None or monotonic() >= deadline:
        return
    lo, hi = box.lb, box.ub
    if lo.shape != hi.shape or lo.ndim < 2 or lo.shape[0] != 1 or spec.y_true.numel() != 1:
        return
    label = int(spec.y_true.item())
    with torch.no_grad():
        center = (lo + hi) * .5
        logits = model(center)
        if logits.ndim != 2 or not 0 <= label < logits.shape[1] or not 2 <= logits.shape[1] <= 64:
            return
    yield from piece_vertices(model, lo, hi, label, logits.shape[1], deadline, max_patterns=max_patterns)


def piece_vertices(model, lo, hi, label, classes, deadline, *, max_patterns):
    """Use a checked classifier and input box to propose vertices for replay.

    Callers own the property and choose the pattern budget. A changed phase
    can invalidate the affine optimum, so score it on the nonlinear model.
    """
    with torch.no_grad():
        indices = torch.arange(classes, device=lo.device)
        rivals = indices[indices != label]
        center = (lo + hi) * .5
        x = center.expand(len(rivals), *center.shape[1:]).contiguous()
    previous = None
    for step in range(max_patterns):
        if monotonic() >= deadline:
            return
        # A VJP with one nonzero target pair per row extracts every piece's
        # affine coefficient in one pass. It leaves module gradients alone.
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            logits = model(x)
            gaps = logits - logits[:, label:label+1]
            targets = gaps[:len(rivals)].gather(1, rivals[:, None])
            # Complementary vertices expose phases hidden behind the center
            # activation pattern. Each such lane follows its best rival.
            objective = targets.sum()
            if len(x) > len(rivals):
                objective = objective + gaps[len(rivals):].index_select(1, rivals).amax(1).sum()
            coeff, = torch.autograd.grad(objective, x)
        with torch.no_grad():
            scores = gaps.detach().index_select(1, rivals).amax(1)
            best = int(scores.argmax())
        if scores[best] >= 0 and monotonic() < deadline:
            yield x[best:best+1].detach()
        with torch.no_grad():
            vertex = torch.where(coeff > 0, hi, lo)
            if step == 0 and lo.ndim == 4:
                opposite = torch.where(coeff > 0, lo, hi)
                x = torch.cat((vertex, lo, hi, vertex, opposite, center))
                continue
            if torch.equal(vertex, x) or (previous is not None and torch.equal(vertex, previous)):
                return
            previous, x = x.detach(), vertex
