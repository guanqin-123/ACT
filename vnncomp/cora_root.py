"""Compatibility entry for shared-input prefix bounds on dense classifiers."""
from vnncomp.split_root import prove_classifier


def prove_cora(onnx_path, vnnlib_path, device, deadline):
    return prove_classifier(onnx_path, vnnlib_path, device, deadline, method="prove_cora", joint=True)
