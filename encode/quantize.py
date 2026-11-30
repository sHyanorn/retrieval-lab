"""Quantize a float32 ONNX encoder to int8 weights, per channel, with ONNX
Runtime's quantize_dynamic: the int8 serving encoders of MiniLM and BGE-base
(D025, D039). The versions are those of encode/quantize-requirements.txt.

usage: python encode/quantize.py IN.onnx OUT.onnx
"""

import sys

import onnxruntime
from onnxruntime.quantization import QuantType, quantize_dynamic


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1:]
    quantize_dynamic(src, dst, per_channel=True, weight_type=QuantType.QInt8)
    print(f"onnxruntime {onnxruntime.__version__}: {src} -> {dst}")


if __name__ == "__main__":
    main()
