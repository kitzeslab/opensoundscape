"""Moved: `ONNXModel` now lives in `opensoundscape.inference` (it no longer needs PyTorch)

This module re-exports it so that `from opensoundscape.ml.onnx_model import ONNXModel`
keeps working.
"""

from opensoundscape.inference.model import ONNXModel

__all__ = ["ONNXModel"]
