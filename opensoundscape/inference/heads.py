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
    def from_torch(cls, module, classes=None):
        """create from an `opensoundscape.ml.shallow_classifier.MLPClassifier` (or any
        torch.nn.Sequential/Module whose Linear layers, in order, form an MLP with ReLUs)

        torch is not imported here: only `module.modules()` and the layers' attributes are used.

        Args:
            module: the trained torch module
            classes: output names; default: the module's `classes` attribute if it has one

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
        return cls(weights, biases, classes=classes)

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
    def to_arrays(self):
        """describe the head as a dict of arrays, e.g. for `np.savez`

        Returns:
            dict with `n_layers` and `weight_i` / `bias_i` for each layer i
        """
        arrays = {"n_layers": np.array(len(self.weights))}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"weight_{i}"] = w
            arrays[f"bias_{i}"] = b
        return arrays

    @classmethod
    def from_arrays(cls, arrays, classes=None):
        """re-create a head from the dict returned by `to_arrays()` (classes are given separately)"""
        n = int(arrays["n_layers"])
        return cls(
            [arrays[f"weight_{i}"] for i in range(n)],
            [arrays[f"bias_{i}"] for i in range(n)],
            classes=classes,
        )

    def save(self, path):
        """save the head to a .npz file (the class names are stored too, if there are any)"""
        arrays = self.to_arrays()
        # class names are stored as a json string so that no pickling is needed to load them
        if self.classes is not None:
            arrays["classes_json"] = np.array(_json_dumps(self.classes))
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path):
        """load a head saved with `save`

        Args:
            path: path of the .npz file

        Returns:
            MLPHead
        """
        with np.load(path, allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files}
        classes = (
            _json_loads(str(arrays.pop("classes_json")))
            if "classes_json" in arrays
            else None
        )
        return cls.from_arrays(arrays, classes=classes)


def _json_dumps(x):
    """json string of x"""
    import json

    return json.dumps(x)


def _json_loads(s):
    """python object from a json string"""
    import json

    return json.loads(s)
