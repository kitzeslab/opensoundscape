"""Classification heads that run on embeddings without a deep learning framework

`MLPHead` is the numpy counterpart of `opensoundscape.ml.shallow_classifier.MLPClassifier`:
a stack of fully connected layers with ReLU activations and a final linear layer. Heads
are trained with PyTorch (see `FrozenBackboneClassifier.fit_head`), then run with numpy.
"""

import numpy as np


class MLPHead:
    """multi-layer perceptron (fully connected layers, ReLU) evaluated with numpy

    Args:
        weights: list of weight matrices, each with shape (n_in, n_out)
        biases: list of bias vectors, each with shape (n_out,)
        classes: optional list of output names, with length n_out of the last layer

    The last layer has no activation (the head returns logits).
    """

    def __init__(self, weights, biases, classes=None):
        if len(weights) != len(biases) or len(weights) == 0:
            raise ValueError(
                "weights and biases must be non-empty lists of equal length"
            )
        self.weights = [np.asarray(w, dtype=np.float32) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float32) for b in biases]
        for i in range(len(weights) - 1):
            if self.weights[i].shape[1] != self.weights[i + 1].shape[0]:
                raise ValueError(
                    f"layer {i} output size does not match layer {i+1} input"
                )
        self.classes = None if classes is None else list(classes)
        if self.classes is not None and len(self.classes) != self.weights[-1].shape[1]:
            raise ValueError(
                f"classes has length {len(self.classes)} but the head has "
                f"{self.weights[-1].shape[1]} outputs"
            )

    @property
    def in_features(self):
        return self.weights[0].shape[0]

    @property
    def out_features(self):
        return self.weights[-1].shape[1]

    @property
    def hidden_layer_sizes(self):
        return tuple(w.shape[1] for w in self.weights[:-1])

    def __call__(self, x):
        """compute logits for embeddings with shape (n, in_features)"""
        x = np.asarray(x, dtype=np.float32)
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            x = np.maximum(x @ w + b, 0.0)
        return x @ self.weights[-1] + self.biases[-1]

    def __repr__(self):
        return (
            f"<MLPHead({self.in_features} -> {self.hidden_layer_sizes} -> "
            f"{self.out_features})>"
        )

    # --- conversion to and from PyTorch ------------------------------------------
    @classmethod
    def from_torch(cls, module, classes=None):
        """create from an `opensoundscape.ml.shallow_classifier.MLPClassifier` (or any
        torch.nn.Sequential/Module whose Linear layers, in order, form an MLP with ReLUs)

        torch is not imported here: only `module.modules()` and the layers' attributes are used.
        """
        linears = [m for m in module.modules() if type(m).__name__ == "Linear"]
        if not linears:
            raise ValueError("module contains no Linear layers")
        # torch stores weights as (n_out, n_in)
        weights = [m.weight.detach().cpu().numpy().T for m in linears]
        biases = [m.bias.detach().cpu().numpy() for m in linears]
        if classes is None:
            classes = getattr(module, "classes", None)
        return cls(weights, biases, classes=classes)

    def to_torch(self):
        """create an `opensoundscape.ml.shallow_classifier.MLPClassifier` with these weights"""
        import torch

        from opensoundscape.ml.shallow_classifier import MLPClassifier

        clf = MLPClassifier(
            input_size=self.in_features,
            output_size=self.out_features,
            hidden_layer_sizes=self.hidden_layer_sizes,
            classes=self.classes,
        )
        linears = [m for m in clf.modules() if isinstance(m, torch.nn.Linear)]
        with torch.no_grad():
            for lin, w, b in zip(linears, self.weights, self.biases):
                lin.weight.copy_(torch.from_numpy(w.T.copy()))
                lin.bias.copy_(torch.from_numpy(b))
        return clf

    # --- saving -----------------------------------------------------------------
    def to_arrays(self):
        """dictionary of arrays (for np.savez) describing the head"""
        arrays = {"n_layers": np.array(len(self.weights))}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"weight_{i}"] = w
            arrays[f"bias_{i}"] = b
        return arrays

    @classmethod
    def from_arrays(cls, arrays, classes=None):
        n = int(arrays["n_layers"])
        return cls(
            [arrays[f"weight_{i}"] for i in range(n)],
            [arrays[f"bias_{i}"] for i in range(n)],
            classes=classes,
        )

    def save(self, path):
        """save weights to a .npz file (classes are stored as strings if present)"""
        arrays = self.to_arrays()
        if self.classes is not None:
            arrays["classes_json"] = np.array(_json_dumps(self.classes))
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files}
        classes = (
            _json_loads(str(arrays.pop("classes_json")))
            if "classes_json" in arrays
            else None
        )
        return cls.from_arrays(arrays, classes=classes)


def _json_dumps(x):
    import json

    return json.dumps(x)


def _json_loads(s):
    import json

    return json.loads(s)
