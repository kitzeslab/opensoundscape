"""`Preprocessor`: an ordered list of `Action`s (prototype of the v1 preprocessing design)

A preprocessor is a list of actions. Each action is a function plus its parameters; the output of
one action is the input of the next, and the input of the first is a clip (or an `Audio`):

    pre = Preprocessor([
        Action(load_audio, sample_rate=32000, duration=5.0, source=True),
        Action(trim_to_duration, duration=5.0),
        Action(Audio.normalize, peak_level=0.25),
        Action(audio_random_gain, augmentation=True),
    ])
    audio = pre(("file.wav", 10.0, 15.0))      # (file, start, end) -> Audio
    audio = pre(my_audio_object)               # loading is skipped for Audio input
    pre.without_augmentations()                # the prediction-time pipeline
    pre.replace("trim_to_duration", duration=3)  # a new preprocessor; nothing is modified in place

Preprocessors are immutable: methods that change something return a new object. They round-trip
through JSON (`to_dict`/`from_dict`/`save`/`load`): functions are stored by importable name, so
lambdas and locally defined functions can be used in a session but not saved. Callable objects
with state (e.g. an overlay with a table of noise clips) implement `get_config()` and a
`from_config(config)` classmethod.

This module needs no torch. It replaces `BasePreprocessor`/`Action`-with-`.params`/`.pipeline`
of `opensoundscape.preprocess.preprocessors` and `.actions`, which remain for compatibility until
the bridge release. `from_legacy_dict` converts a saved legacy preprocessor.
"""

import copy
import importlib
import inspect
import json
from pathlib import Path

import numpy as np

from opensoundscape.audio import Audio
from opensoundscape.preprocess import _io
from opensoundscape.preprocess.action_functions import ACTION_FN_DICT
from opensoundscape.preprocess.utils import PreprocessingError

FORMAT = "opensoundscape.Preprocessor"
FORMAT_VERSION = 1


# ---------------------------------------------------------------------------------------------
# functions for actions
# ---------------------------------------------------------------------------------------------
def _parse_clip(clip):
    """-> (file, start, end or None) from a path, (file, start), (file, start, end) or a row of a clip table"""
    if isinstance(clip, (str, Path)):
        return str(clip), 0.0, None
    if hasattr(clip, "name") and isinstance(clip.name, tuple):  # pandas row
        clip = clip.name
    file, *rest = clip
    start = float(rest[0]) if rest and rest[0] is not None else 0.0
    end = float(rest[1]) if len(rest) > 1 and rest[1] is not None else None
    return str(file), start, end


def load_audio(
    clip,
    sample_rate=None,
    duration=None,
    resample_type="soxr_hq",
    dtype=np.float32,
    out_of_bounds_mode="ignore",
):
    """load a clip of an audio file as `Audio`

    Args:
        clip: a path, `(file, start)`, or `(file, start, end)`. The clip's length is `end - start`
            when `end` is given, else `duration`, else the rest of the file.
        sample_rate: resample to this rate (None keeps the file's rate)
        duration: length in seconds used when the clip has no end time
        resample_type, dtype, out_of_bounds_mode: see `Audio.from_file`
    """
    file, start, end = _parse_clip(clip)
    length = duration if end is None else end - start
    return Audio.from_file(
        file,
        sample_rate=sample_rate,
        resample_type=resample_type,
        dtype=dtype,
        offset=start,
        duration=length,
        load_metadata=False,
        out_of_bounds_mode=out_of_bounds_mode,
    )


def trim_to_duration(audio, duration, extend=True, random_start=False, tol=1e-10):
    """trim audio to `duration` seconds, from the start or a random position

    Args:
        extend: if True, shorter audio is extended with silence; if False it raises a ValueError
        random_start: if True, take a random segment of the audio (data augmentation)
        tol: tolerance in seconds for deciding that audio is long enough
    """
    if duration is None:
        return audio
    if len(audio.samples) == 0:
        raise ValueError("received zero-length audio")
    if extend:
        audio = audio.extend_to(duration)
    elif audio.duration + tol < duration:
        raise ValueError(
            f"audio is {audio.duration} sec but {duration} sec are required "
            "(use extend=True to extend short clips with silence)"
        )
    start = np.random.uniform() * (audio.duration - duration) if random_start else 0
    return audio.trim(start, start + duration)


class Overlay:
    """action: add a randomly chosen background clip to the audio (labels are not changed)

    Use as `Action(Overlay(sources, weight=(0.1, 0.5), prob=0.5), name="overlay", augmentation=True)`.
    The partner clip is loaded here, in audio space, and resampled/trimmed/extended to match.

    Args:
        sources: audio files, or clips `(file, start, end)`, to draw from
        weight: weight of the partner in the sum `(1 - w) * audio + w * partner`, a number
            or a `(low, high)` range to draw from uniformly
        prob: probability that an overlay is applied to a given clip
    """

    def __init__(self, sources, weight=(0.1, 0.5), prob=0.5):
        self.sources = [
            str(s) if isinstance(s, (str, Path)) else tuple(s) for s in sources
        ]
        if len(self.sources) == 0:
            raise ValueError("Overlay needs at least one source clip")
        self.weight = weight
        self.prob = prob

    def __call__(self, audio):
        if np.random.uniform() >= self.prob:
            return audio
        file, start, end = _parse_clip(
            self.sources[np.random.randint(len(self.sources))]
        )
        other = load_audio(
            (file, start, end if end is not None else None),
            sample_rate=audio.sample_rate,
            duration=audio.duration,
        )
        other = other.extend_to(audio.duration).trim(0, audio.duration)
        w = self.weight if np.isscalar(self.weight) else np.random.uniform(*self.weight)
        n = min(len(audio.samples), len(other.samples))
        mixed = (1 - w) * audio.samples[:n] + w * other.samples[:n]
        return Audio(mixed.astype(audio.samples.dtype), audio.sample_rate)

    def get_config(self):
        return dict(sources=self.sources, weight=self.weight, prob=self.prob)

    @classmethod
    def from_config(cls, config):
        return cls(**config)


def spectrogram_to_tensor(spectrogram, shape=None, channels=1, **kwargs):
    """`Spectrogram.to_image` returning a torch tensor (needs torch)"""
    return spectrogram.to_image(
        shape=None if shape is None else list(shape),
        channels=channels,
        return_type="torch",
        **kwargs,
    )


# ---------------------------------------------------------------------------------------------
# names <-> functions
# ---------------------------------------------------------------------------------------------
def _resolve(name):
    """function or class from a registered or importable dotted name"""
    if name in ACTION_FN_DICT:
        return ACTION_FN_DICT[name]
    parts = name.split(".")
    for i in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
            for part in parts[i:]:
                obj = getattr(obj, part)
            return obj
        except (ImportError, AttributeError):
            continue
    raise ValueError(f"could not find a function or class named {name!r}")


def _is_stateful_object(fn):
    return not isinstance(fn, (type,)) and not inspect.isroutine(fn)


def _default_params(fn):
    """defaults of all arguments after the first (the first is the incoming data)"""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}, set()
    params = list(sig.parameters.values())
    params = params[1:]  # the incoming data (or `self`)
    defaults, required = {}, set()
    for p in params:
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.default is p.empty:
            required.add(p.name)
        else:
            defaults[p.name] = p.default
    return defaults, required


class Action:
    """one step of a `Preprocessor`: `fn(x, **params)`

    Args:
        fn: a function (or method, e.g. `Audio.normalize`) whose first argument is the incoming
            data, a callable object with `get_config()`/`from_config()`, or a dotted name
            (a registered action function or an importable function)
        name: name of the action in a preprocessor [default: name of the function]
        augmentation: True for actions that are only applied for data augmentation; they are
            removed by `Preprocessor.without_augmentations()`
        source: True for the action that loads the data from a clip; it is skipped when a
            preprocessor is called with an `Audio` object
        **params: arguments of `fn`. The defaults of `fn` are recorded as well, so that a saved
            preprocessor does not change if a default changes later.
    """

    def __init__(self, fn, name=None, augmentation=False, source=False, **params):
        if isinstance(fn, str):
            fn = _resolve(fn)
        self.fn = fn
        self.augmentation = bool(augmentation)
        self.source = bool(source)
        if _is_stateful_object(fn):
            self.params = dict(params)
        else:
            defaults, required = _default_params(fn)
            unknown = set(params) - set(defaults) - required
            has_var_kw = (
                any(
                    p.kind == p.VAR_KEYWORD
                    for p in inspect.signature(fn).parameters.values()
                )
                if callable(fn)
                else False
            )
            if unknown and not has_var_kw:
                raise TypeError(
                    f"{self._fn_label(fn)} has no argument(s) {sorted(unknown)}"
                )
            missing = required - set(params)
            if missing:
                raise TypeError(
                    f"{self._fn_label(fn)} requires argument(s) {sorted(missing)}"
                )
            self.params = {**defaults, **params}
        self.name = name or self._fn_label(fn)

    @staticmethod
    def _fn_label(fn):
        return getattr(fn, "__name__", type(fn).__name__)

    def __call__(self, x):
        return self.fn(x, **self.params)

    def replace(self, **params):
        """a copy of this action with some parameters changed"""
        new = copy.copy(self)
        new.params = {**self.params, **params}
        return new

    def __repr__(self):
        flags = (" [augmentation]" if self.augmentation else "") + (
            " [source]" if self.source else ""
        )
        return f"Action({self.name}{flags}, {self.params})"

    # --- serialization
    def to_dict(self):
        fn = self.fn
        d = dict(name=self.name, augmentation=self.augmentation, source=self.source)
        if _is_stateful_object(fn):
            if not hasattr(fn, "get_config"):
                raise ValueError(
                    f"action {self.name!r}: objects used as actions need get_config() and "
                    "from_config() to be saved"
                )
            d["fn"] = _io.build_name(fn)
            d["config"] = fn.get_config()
        else:
            name = _io.build_name(fn)
            if "<lambda>" in name or "<locals>" in name:
                raise ValueError(
                    f"action {self.name!r} uses {name}, which cannot be saved. "
                    "Define the function at the top level of a module."
                )
            d["fn"] = name
        d["params"] = copy.deepcopy(self.params)
        return d

    @classmethod
    def from_dict(cls, d):
        fn = _resolve(d["fn"])
        if "config" in d:
            fn = fn.from_config(d["config"])
        return cls(
            fn,
            name=d.get("name"),
            augmentation=d.get("augmentation", False),
            source=d.get("source", False),
            **d.get("params", {}),
        )


class Preprocessor:
    """an ordered, immutable list of `Action`s; see the module docstring"""

    def __init__(self, actions):
        self.actions = tuple(actions)
        names = [a.name for a in self.actions]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(
                f"action names must be unique, got duplicates: {sorted(dupes)}. "
                "Pass name=... to Action."
            )

    # --- list-like access
    @property
    def names(self):
        return [a.name for a in self.actions]

    def __len__(self):
        return len(self.actions)

    def __iter__(self):
        return iter(self.actions)

    def __getitem__(self, key):
        if isinstance(key, str):
            try:
                return self.actions[self.names.index(key)]
            except ValueError:
                raise KeyError(f"no action named {key!r}; names: {self.names}")
        return self.actions[key]

    def __repr__(self):
        return "Preprocessor([\n  " + ",\n  ".join(map(repr, self.actions)) + "\n])"

    def _param(self, key):
        for a in self.actions:
            if key in a.params:
                return a.params[key]
        return None

    @property
    def sample_rate(self):
        """sample rate of the first action with a `sample_rate` parameter (None if none)"""
        return self._param("sample_rate")

    @property
    def sample_duration(self):
        """`duration` of the action named "trim_to_duration" (None if not present)"""
        return (
            self["trim_to_duration"].params["duration"]
            if "trim_to_duration" in self.names
            else None
        )

    # --- running
    def __call__(self, x, trace=False):
        """run the actions on a clip or `Audio`

        Args:
            x: a clip (path, `(file, start)`, `(file, start, end)`, or a row of a clip table), or an
                `Audio` (then `source` actions are skipped, and the audio is resampled to the
                preprocessor's `sample_rate` if it differs)
            trace: if True, return a dictionary of each action's output instead of the final value
        """
        outputs = {}
        if isinstance(x, Audio):
            for a in self.actions:
                if a.source:
                    sr = a.params.get("sample_rate")
                    if sr is not None and x.sample_rate != sr:
                        x = x.resample(
                            sr, resample_type=a.params.get("resample_type") or "soxr_hq"
                        )
        for a in self.actions:
            if a.source and isinstance(x, Audio):
                continue
            try:
                x = a(x)
            except Exception as exc:
                raise PreprocessingError(
                    f"action {a.name!r} failed on input {x if isinstance(x, (str, tuple)) else type(x).__name__}"
                ) from exc
            if trace:
                outputs[a.name] = x
        return outputs if trace else x

    # --- changing (returns new preprocessors)
    def _index(self, name):
        if name not in self.names:
            raise KeyError(f"no action named {name!r}; names: {self.names}")
        return self.names.index(name)

    def replace(self, name, **params):
        """a new preprocessor with some parameters of one action changed"""
        i = self._index(name)
        acts = list(self.actions)
        acts[i] = acts[i].replace(**params)
        return Preprocessor(acts)

    def replace_action(self, name, action):
        acts = list(self.actions)
        acts[self._index(name)] = action
        return Preprocessor(acts)

    def insert_after(self, name, action):
        acts = list(self.actions)
        acts.insert(self._index(name) + 1, action)
        return Preprocessor(acts)

    def insert_before(self, name, action):
        acts = list(self.actions)
        acts.insert(self._index(name), action)
        return Preprocessor(acts)

    def remove(self, name):
        acts = list(self.actions)
        del acts[self._index(name)]
        return Preprocessor(acts)

    def without_augmentations(self):
        """the preprocessor for prediction: all augmentation actions removed"""
        return Preprocessor([a for a in self.actions if not a.augmentation])

    # --- serialization
    def to_dict(self):
        return dict(
            format=FORMAT,
            version=FORMAT_VERSION,
            actions=[a.to_dict() for a in self.actions],
        )

    @classmethod
    def from_dict(cls, d):
        if d.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} dictionary (format={d.get('format')!r})")
        return cls([Action.from_dict(a) for a in d["actions"]])

    def save(self, path):
        """save as json (or yaml, if the path ends in .yaml)"""
        path = str(path)
        if path.lower().endswith((".yaml", ".yml")):
            import yaml

            with open(path, "w") as f:
                yaml.dump(
                    json.loads(json.dumps(self.to_dict(), cls=_io.NumpyTypeEncoder)),
                    f,
                    sort_keys=False,
                )
        else:
            with open(path, "w") as f:
                json.dump(self.to_dict(), f, cls=_io.NumpyTypeEncoder, indent=1)

    @classmethod
    def load(cls, path):
        path = str(path)
        with open(path) as f:
            if path.lower().endswith((".yaml", ".yml")):
                import yaml

                d = yaml.safe_load(f)
                d = json.loads(json.dumps(d), cls=_io.NumpyTypeDecoder)
            else:
                d = json.load(f, cls=_io.NumpyTypeDecoder)
        return cls.from_dict(d)


# ---------------------------------------------------------------------------------------------
# ready-made preprocessors
# ---------------------------------------------------------------------------------------------
def audio_preprocessor(
    sample_duration,
    sample_rate=None,
    extend_short_clips=True,
    resample_type="soxr_hq",
    peak_level=None,
):
    """load a clip, resample, trim/extend to a fixed length, optionally peak-normalize

    Replaces `AudioPreprocessor` and the light inference `AudioFrontend`.
    """
    actions = [
        Action(
            load_audio,
            sample_rate=sample_rate,
            duration=sample_duration,
            resample_type=resample_type,
            source=True,
        ),
        Action(trim_to_duration, duration=sample_duration, extend=extend_short_clips),
    ]
    if peak_level is not None:
        actions.append(Action(Audio.normalize, name="normalize", peak_level=peak_level))
    return Preprocessor(actions)


# ---------------------------------------------------------------------------------------------
# converting saved legacy preprocessors
# ---------------------------------------------------------------------------------------------
def from_legacy_dict(d):
    """a `Preprocessor` from the dictionary of a legacy preprocessor (`BasePreprocessor.to_dict()`)

    Supports the built-in actions of `AudioPreprocessor`/`SpectrogramPreprocessor` and any
    `Action` of a registered function. Bypassed actions are dropped. Raises NotImplementedError for
    actions that have no equivalent yet (overlay, torch transform lists).
    """
    attrs = d["attributes"]
    duration, rate = attrs.get("sample_duration"), attrs.get("sample_rate")
    shape = [attrs.get("height"), attrs.get("width")]
    actions = []
    for name, a in d["pipeline"].items():
        if a.get("bypass"):
            continue
        cls = a["class"].split(".")[-1]
        params = dict(a["params"])
        aug = a.get("is_augmentation", False)
        if cls == "AudioClipLoader":
            params = {
                k: v
                for k, v in params.items()
                if k in ("resample_type", "dtype", "out_of_bounds_mode")
            }
            actions.append(
                Action(
                    load_audio,
                    name=name,
                    source=True,
                    sample_rate=rate,
                    duration=duration,
                    **params,
                )
            )
        elif cls == "AudioTrim":
            actions.append(
                Action(
                    trim_to_duration,
                    name=name,
                    augmentation=aug,
                    duration=params["target_duration"],
                    extend=params.get("extend", True),
                    random_start=params.get("random_trim", False),
                    tol=params.get("tol", 1e-10),
                )
            )
        elif cls == "SpectrogramToTensor":
            params.pop("return_type", None)
            params["shape"] = shape if any(s is not None for s in shape) else None
            actions.append(Action(spectrogram_to_tensor, name=name, **params))
        elif cls == "Action":
            actions.append(
                Action(a["action_fn"], name=name, augmentation=aug, **params)
            )
        else:
            raise NotImplementedError(
                f"legacy action {name!r} of class {a['class']} cannot be converted yet"
            )
    return Preprocessor(actions)
