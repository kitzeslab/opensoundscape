"""Classification heads that run on embeddings without a deep learning framework

`MLPHead` is the numpy counterpart of `opensoundscape.ml.shallow_classifier.MLPClassifier`:
a stack of fully connected layers with ReLU activations and a final linear layer. Heads
are trained with PyTorch (see `FrozenModel.fit_head`), then run with numpy. They are stored in
a folder as `head.json` (settings) and `weights.safetensors` (arrays), which needs no pickling
and no PyTorch to read.
"""

import json
import os

import numpy as np
from safetensors.numpy import load_file, save_file

HEAD_FORMAT = "opensoundscape.head"
HEAD_SCHEMA_VERSION = 1


class MLPHead:
    """multi-layer perceptron (fully connected layers, ReLU) evaluated with numpy

    The last layer has no activation (the head returns logits).

    Args:
        weights: list of weight matrices, each with shape (n_in, n_out)
        biases: list of bias vectors, each with shape (n_out,)
        classes: optional list of output names, with length n_out of the last layer
        reads: name of the model output (embedding) that the head takes as input; None means
            the model's default embedding output
        metadata: optional dict of JSON-friendly information stored with the head, e.g. a
            summary of the training data and metrics
    """

    def __init__(self, weights, biases, classes=None, reads=None, metadata=None):
        # check that the layers are consistent: one bias per weight matrix, at least one layer
        if len(weights) != len(biases) or len(weights) == 0:
            raise ValueError(
                "weights and biases must be non-empty lists of equal length"
            )
        # store the parameters as float32 arrays
        self.weights = [np.asarray(w, dtype=np.float32) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float32) for b in biases]
        # raise an error if one layer's output size differs from the next layer's input size
        for i in range(len(weights) - 1):
            if self.weights[i].shape[1] != self.weights[i + 1].shape[0]:
                raise ValueError(
                    f"layer {i} output size does not match layer {i+1} input"
                )
        # optional output names; must have one per output of the last layer
        self.classes = None if classes is None else list(classes)
        if self.classes is not None and len(self.classes) != self.weights[-1].shape[1]:
            raise ValueError(
                f"classes has length {len(self.classes)} but the head has "
                f"{self.weights[-1].shape[1]} outputs"
            )
        self.reads = reads
        self.metadata = {} if metadata is None else dict(metadata)

    @property
    def in_features(self):
        """number of inputs (the embedding size)"""
        return self.weights[0].shape[0]

    @property
    def out_features(self):
        """number of outputs (the number of classes)"""
        return self.weights[-1].shape[1]

    @property
    def hidden_layer_sizes(self):
        """tuple with the number of units of each hidden layer (empty for a linear head)"""
        return tuple(w.shape[1] for w in self.weights[:-1])

    def __call__(self, x):
        """compute the head's outputs

        Args:
            x: embeddings, array with shape (n, in_features)

        Returns:
            float32 array of logits with shape (n, out_features)
        """
        x = np.asarray(x, dtype=np.float32)
        # hidden layers: linear map then ReLU
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            x = np.maximum(x @ w + b, 0.0)
        # final layer: linear, no activation
        return x @ self.weights[-1] + self.biases[-1]

    def __repr__(self):
        return (
            f"<MLPHead({self.in_features} -> {self.hidden_layer_sizes} -> "
            f"{self.out_features})>"
        )

    # --- conversion to and from PyTorch ------------------------------------------
    @classmethod
    def from_torch(cls, module, classes=None, reads=None, metadata=None):
        """create from an `opensoundscape.ml.shallow_classifier.MLPClassifier` (or any
        torch.nn.Sequential/Module whose Linear layers, in order, form an MLP with ReLUs)

        torch is not imported here: only `module.modules()` and the layers' attributes are used.

        Args:
            module: the trained torch module
            classes: output names; default: the module's `classes` attribute if it has one
            reads, metadata: see the class docstring

        Returns:
            MLPHead with a copy of the module's weights
        """
        # the module's Linear layers, in order, are the layers of the head
        linears = [m for m in module.modules() if type(m).__name__ == "Linear"]
        if not linears:
            raise ValueError("module contains no Linear layers")
        # copy the parameters to numpy; torch stores weights as (n_out, n_in), we use (n_in, n_out)
        weights = [m.weight.detach().cpu().numpy().T for m in linears]
        biases = [m.bias.detach().cpu().numpy() for m in linears]
        if classes is None:
            classes = getattr(module, "classes", None)
        return cls(weights, biases, classes=classes, reads=reads, metadata=metadata)

    def to_torch(self):
        """create an `opensoundscape.ml.shallow_classifier.MLPClassifier` with these weights

        Returns:
            MLPClassifier (needs torch), e.g. for further training of this head
        """
        import torch

        from opensoundscape.ml.shallow_classifier import MLPClassifier

        clf = MLPClassifier(
            input_size=self.in_features,
            output_size=self.out_features,
            hidden_layer_sizes=self.hidden_layer_sizes,
            classes=self.classes,
        )
        # copy this head's parameters into the torch layers
        linears = [m for m in clf.modules() if isinstance(m, torch.nn.Linear)]
        with torch.no_grad():
            for lin, w, b in zip(linears, self.weights, self.biases):
                lin.weight.copy_(torch.from_numpy(w.T.copy()))
                lin.bias.copy_(torch.from_numpy(b))
        return clf

    # --- saving -----------------------------------------------------------------
    def save(self, directory):
        """save the head in a folder as `head.json` and `weights.safetensors`

        Args:
            directory: folder to write to (created if it does not exist)
        """
        os.makedirs(directory, exist_ok=True)
        # the arrays: weight_i has shape (n_in, n_out), bias_i has shape (n_out,)
        tensors = {}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            tensors[f"weight_{i}"] = np.ascontiguousarray(w)
            tensors[f"bias_{i}"] = np.ascontiguousarray(b)
        # safetensors also keeps a small string header, so the weights file identifies itself
        save_file(
            tensors,
            os.path.join(directory, "weights.safetensors"),
            metadata={"format": HEAD_FORMAT, "type": "mlp"},
        )
        # everything else (class names, which embedding is read, notes) goes in json
        settings = dict(
            format=HEAD_FORMAT,
            schema_version=HEAD_SCHEMA_VERSION,
            type="mlp",
            n_layers=len(self.weights),
            classes=None if self.classes is None else _plain_list(self.classes),
            reads=self.reads,
            metadata=self.metadata,
        )
        with open(os.path.join(directory, "head.json"), "w") as f:
            json.dump(settings, f, indent=2)

    @classmethod
    def load(cls, directory):
        """load a head saved with `save`

        Args:
            directory: folder containing `head.json` and `weights.safetensors`

        Returns:
            MLPHead
        """
        with open(os.path.join(directory, "head.json")) as f:
            settings = json.load(f)
        # refuse files of another kind, or written by a newer version of this package
        if settings.get("format") != HEAD_FORMAT or settings.get("type") != "mlp":
            raise ValueError(f"{directory} is not a saved MLPHead")
        if settings["schema_version"] > HEAD_SCHEMA_VERSION:
            raise ValueError(
                f"head schema version {settings['schema_version']} is newer than this "
                f"version of OpenSoundscape supports ({HEAD_SCHEMA_VERSION})"
            )
        tensors = load_file(os.path.join(directory, "weights.safetensors"))
        n = settings["n_layers"]
        return cls(
            [tensors[f"weight_{i}"] for i in range(n)],
            [tensors[f"bias_{i}"] for i in range(n)],
            classes=settings["classes"],
            reads=settings["reads"],
            metadata=settings["metadata"],
        )


def _plain_list(values):
    """list of python values for a sequence that may contain numpy scalars (for json)"""
    return [v.item() if hasattr(v, "item") else v for v in values]
