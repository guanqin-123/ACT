"""Attribute a checked ONNX program to the equations used by a root solver."""
from hashlib import sha256

from act.front_end.vnnlib_loader.graph_contract import Coefficients, graph_signature
from act.util.device_manager import require_gradual_underflow
from vnncomp.run_evidence import attempt


def identify(raw, *, method, references, layouts, policy=Coefficients.FIXED, canonicalize=None):
    """Map a recognized graph back to its audited reference for layout selection."""
    require_gradual_underflow()
    digest = sha256(raw).hexdigest()
    if digest in references:
        return digest
    signature = graph_signature(raw, policy)
    if signature not in layouts and canonicalize is not None:
        # Validate the original graph before renaming, then verify the result
        # under the same coefficient policy.
        signature = graph_signature(canonicalize(raw), policy)
    reference = layouts.get(signature)
    if reference is None or reference not in references:
        raise ValueError("unsupported graph layout")
    attempt(method, "binding", "matched",
            f"{policy.value}, graph={digest}, layout={signature}, reference={reference}")
    return reference
