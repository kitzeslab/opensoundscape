"""A tiny ONNX model with known behavior, for testing inference without PyTorch

embedding = mean(|audio|) in 4 equal segments of the clip; classifier = embedding @ W + b
"""

import numpy as np

SR = 8000
DUR = 1.0
N = int(SR * DUR)
CLASSES = ["x", "y", "z"]


def toy_weights():
    rng = np.random.default_rng(0)
    return rng.standard_normal((4, 3)).astype(np.float32), rng.standard_normal(
        3
    ).astype(np.float32)


def reference_outputs(waveforms, W, b):
    """numpy version of the toy model"""
    emb = np.abs(waveforms).reshape(len(waveforms), 4, -1).mean(axis=2)
    return emb, emb @ W + b


def make_toy_onnx_bytes(with_metadata=True):
    """serialized ONNX model (input "audio" with shape (batch, 1, N))"""
    from onnx import TensorProto, helper, numpy_helper

    W, b = toy_weights()
    nodes = [
        helper.make_node("Abs", ["audio"], ["a"]),
        helper.make_node("Reshape", ["a", "shape"], ["segments"]),  # (n, 4, N/4)
        helper.make_node(
            "ReduceMean", ["segments"], ["embedding"], axes=[2], keepdims=0
        ),
        helper.make_node("MatMul", ["embedding", "W"], ["mm"]),
        helper.make_node("Add", ["mm", "b"], ["classifier"]),
    ]
    graph = helper.make_graph(
        nodes,
        "toy",
        [helper.make_tensor_value_info("audio", TensorProto.FLOAT, ["batch", 1, N])],
        [
            helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["batch", 4]),
            helper.make_tensor_value_info(
                "classifier", TensorProto.FLOAT, ["batch", 3]
            ),
        ],
        initializer=[
            numpy_helper.from_array(np.array([0, 4, -1], dtype=np.int64), "shape"),
            numpy_helper.from_array(W, "W"),
            numpy_helper.from_array(b, "b"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    if with_metadata:
        for k, v in dict(
            sample_rate=str(SR),
            sample_duration=str(DUR),
            classes='["x", "y", "z"]',
            class_outputs_key="classifier",  # (the flat keys of OpenSoundscape 0.13 exports)
            embedding_outputs_key="embedding",
        ).items():
            entry = model.metadata_props.add()
            entry.key, entry.value = k, v
    return model.SerializeToString()
