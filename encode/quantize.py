"""Quantize a float32 ONNX encoder to int8 weights, per channel, with ONNX
Runtime's quantize_dynamic: the int8 serving encoders of MiniLM and BGE-base
(D025, D039). The versions are those of encode/quantize-requirements.txt.

usage: python encode/quantize.py IN.onnx OUT.onnx
"""

import os
import sys

# ONNX Runtime sends telemetry to Microsoft unless this is set before it starts (D089).
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

import onnx
import onnxruntime
from onnxruntime.quantization import QuantType, quantize_dynamic


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1:]
    # BGE-base's file (D009) is an optimized graph whose fused operators are
    # ONNX Runtime's own, and ONNX's shape inference gives their outputs no
    # type; they are float32. The quantizer reads DefaultTensorType only for
    # a tensor without a type, so MiniLM's output is the same with it.
    quantize_dynamic(
        src,
        dst,
        per_channel=True,
        weight_type=QuantType.QInt8,
        extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT},
    )
    print(f"onnxruntime {onnxruntime.__version__}: {src} -> {dst}")


if __name__ == "__main__":
    main()
