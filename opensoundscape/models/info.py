"""Descriptions of what a model takes and returns: `OutputSpec` and `ModelInfo`

A model maps audio to a dictionary of named outputs. `ModelInfo` says what audio the model
expects (sample rate, window length) and `OutputSpec` says what kind of data each named output
is, so that `run()` can return the right container (`Scores`, `Features`) for each output.
"""

# the kinds of output that models can declare, and the container that holds each
#   "scores":   one value per clip and class -> `opensoundscape.data.Scores`
#   "features": any other per-clip array (embeddings, spectrograms, ...) -> `Features`
OUTPUT_KINDS = ("scores", "features")


class OutputSpec:
    """what one named output of a model is

    Args:
        kind: one of `OUTPUT_KINDS`: "scores" or "features"
        columns: for "scores", the class names, one per entry of the last axis of the output
            (None if not known); for "features", optional feature names for 2-d outputs
    """

    def __init__(self, kind, columns=None):
        # raise an error for kinds that have no container
        if kind not in OUTPUT_KINDS:
            raise ValueError(f"output kind must be one of {OUTPUT_KINDS}, got {kind!r}")
        self.kind = kind
        self.columns = None if columns is None else [_plain(c) for c in columns]

    def to_dict(self):
        """JSON-friendly dict, from which `from_dict` re-creates the spec"""
        return dict(kind=self.kind, columns=self.columns)

    @classmethod
    def from_dict(cls, d):
        """re-create an OutputSpec from the dict returned by `to_dict()`"""
        return cls(d["kind"], d.get("columns"))

    def __repr__(self):
        n = "?" if self.columns is None else len(self.columns)
        return f"OutputSpec({self.kind!r}, columns={n})"


class ModelInfo:
    """what audio a model expects and what outputs it returns

    Args:
        sample_rate: sample rate (Hz) of the audio the model takes
        sample_duration: length in seconds of the audio windows the model takes (None for
            models that accept audio of any length)
        outputs: dict {output name: OutputSpec} of the outputs that `run()` can return
    """

    def __init__(self, sample_rate, sample_duration, outputs):
        self.sample_rate = sample_rate
        self.sample_duration = sample_duration
        self.outputs = dict(outputs)

    def to_dict(self):
        """JSON-friendly dict, from which `from_dict` re-creates the info"""
        return dict(
            sample_rate=self.sample_rate,
            sample_duration=self.sample_duration,
            outputs={k: v.to_dict() for k, v in self.outputs.items()},
        )

    @classmethod
    def from_dict(cls, d):
        """re-create a ModelInfo from the dict returned by `to_dict()`"""
        return cls(
            d["sample_rate"],
            d["sample_duration"],
            {k: OutputSpec.from_dict(v) for k, v in d["outputs"].items()},
        )

    def __repr__(self):
        return (
            f"ModelInfo(sample_rate={self.sample_rate}, "
            f"sample_duration={self.sample_duration}, outputs={self.outputs})"
        )


def _plain(x):
    """a python value for a numpy scalar (class names may be numpy values), else x unchanged"""
    return x.item() if hasattr(x, "item") else x
