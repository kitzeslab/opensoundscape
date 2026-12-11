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
    # a bare path means "the whole file, from the beginning"
    if isinstance(clip, (str, Path)):
        return str(clip), 0.0, None
    # a row of a clip table (a pandas Series) carries (file, start, end) as its index label
    if hasattr(clip, "name") and isinstance(clip.name, tuple):
        clip = clip.name
    # tuples are (file,), (file, start) or (file, start, end); missing parts get defaults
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
    # the clip's own end time wins; otherwise load `duration` seconds (or the rest of the file)
    length = duration if end is None else end - start
    # load only the requested segment, resampled while loading. Metadata parsing is skipped
    # because it is slow and the preprocessing pipeline never uses it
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
    # nothing to do if no target length was requested
    if duration is None:
        return audio
    if len(audio.samples) == 0:
        raise ValueError("received zero-length audio")
    if extend:
        # pad short audio with silence at the end (does nothing if it is long enough)
        audio = audio.extend_to(duration)
    elif audio.duration + tol < duration:
        # padding not allowed: a short clip is an error
        raise ValueError(
            f"audio is {audio.duration} sec but {duration} sec are required "
            "(use extend=True to extend short clips with silence)"
        )
    # choose where the kept segment starts: anywhere that leaves `duration` seconds
    # (random, for augmentation) or at the beginning (deterministic, for prediction)
    start = np.random.uniform() * (audio.duration - duration) if random_start else 0
    return audio.trim(start, start + duration)


class Overlay:
    """action: add a randomly chosen background clip to the audio (labels are not changed)

    Use as `Action(Overlay(sources, weight=(0.1, 0.8), prob=0.5), name="overlay", augmentation=True)`.
    The partner clip is loaded here, in audio space, and resampled/trimmed/extended to match.

    Args:
        sources: audio files, or clips `(file, start, end)`, to draw from
        weight: weight of the partner in the sum `(1 - w) * audio + w * partner`, a number
            or a `(low, high)` range to draw from uniformly
        prob: probability that an overlay is applied to a given clip
    """

    def __init__(self, sources, weight=(0.1, 0.8), prob=0.75):
        # store clips in a plain, JSON-friendly form: path strings or (file, start, end) tuples
        self.sources = [
            str(s) if isinstance(s, (str, Path)) else tuple(s) for s in sources
        ]
        if len(self.sources) == 0:
            raise ValueError("Overlay needs at least one source clip")
        self.weight = weight
        self.prob = prob

    def __call__(self, audio):
        # with probability 1 - prob, leave this clip unchanged
        if np.random.uniform() >= self.prob:
            return audio
        # draw a random partner clip from the sources
        file, start, end = _parse_clip(
            self.sources[np.random.randint(len(self.sources))]
        )
        # load the partner at the main audio's sample rate, for at most its duration
        other = load_audio(
            (file, start, end),
            sample_rate=audio.sample_rate,
            duration=audio.duration,
        )
        # ensure the other clip matches the duration of the main audio
        other = other.extend_to(audio.duration).trim(0, audio.duration)
        # choose weight for the overlayed audio
        w = self.weight if np.isscalar(self.weight) else np.random.uniform(*self.weight)
        # generate mixed audio signal via weighted sum
        # (n guards against a one-sample length difference from resampling)
        n = min(len(audio.samples), len(other.samples))
        mixed = (1 - w) * audio.samples[:n] + w * other.samples[:n]
        # return new Audio (Audio objects are immutable) with the original dtype and rate
        return Audio(mixed.astype(audio.samples.dtype), audio.sample_rate)

    def get_config(self):
        # the settings needed to re-create this object when a saved preprocessor is loaded
        return dict(sources=self.sources, weight=self.weight, prob=self.prob)

    @classmethod
    def from_config(cls, config):
        return cls(**config)


def spectrogram_to_tensor(spectrogram, shape=None, channels=1, **kwargs):
    """`Spectrogram.to_image` returning a torch tensor (needs torch)"""
    # shape is (height, width) of the output image; None keeps the spectrogram's own size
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
    # functions registered for preprocessing (including all Audio/Spectrogram methods)
    if name in ACTION_FN_DICT:
        return ACTION_FN_DICT[name]
    # otherwise import it: try the longest module path first, then walk the rest as attributes
    # ("a.b.Class.method" = module a.b, then Class, then method)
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
    """True for callable objects (instances with their own settings), False for functions,
    methods and classes"""
    return not isinstance(fn, (type,)) and not inspect.isroutine(fn)


def _default_params(fn):
    """defaults of all arguments after the first (the first is the incoming data)"""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}, set()
    # the first argument receives the incoming data (or is `self` of an unbound method)
    params = list(sig.parameters.values())[1:]
    defaults, required = {}, set()
    for p in params:
        # *args / **kwargs are not parameters we can record
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        # arguments without a default must be provided by the user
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
            # a callable object keeps its own settings; params are just extra call arguments
            self.params = dict(params)
        else:
            # validate the arguments now, so mistakes surface when the action is created
            # rather than in the middle of processing a dataset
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
            # (a function with **kwargs accepts any argument name)
            if unknown and not has_var_kw:
                raise TypeError(
                    f"{self._fn_label(fn)} has no argument(s) {sorted(unknown)}"
                )
            missing = required - set(params)
            if missing:
                raise TypeError(
                    f"{self._fn_label(fn)} requires argument(s) {sorted(missing)}"
                )
            # record the defaults too, so the saved preprocessor is self-contained
            self.params = {**defaults, **params}
        # actions are addressed by name in a Preprocessor
        self.name = name or self._fn_label(fn)

    @staticmethod
    def _fn_label(fn):
        return getattr(fn, "__name__", type(fn).__name__)

    def __call__(self, x):
        # the incoming data is the first argument; everything else comes from params
        return self.fn(x, **self.params)

    def replace(self, **params):
        """a copy of this action with some parameters changed"""
        # copy (shallow) rather than modify, so existing preprocessors are never changed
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
            # objects are stored as their class name plus their settings
            if not hasattr(fn, "get_config"):
                raise ValueError(
                    f"action {self.name!r}: objects used as actions need get_config() and "
                    "from_config() to be saved"
                )
            d["fn"] = _io.build_name(fn)
            d["config"] = fn.get_config()
        else:
            # functions are stored by importable name, which lambdas and nested functions lack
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
        # a "config" means the action was an object: re-create it from its settings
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
        # a tuple, so the list of actions cannot be changed after creation
        self.actions = tuple(actions)
        # names identify actions for replace/insert/remove, so they must be unique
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
        # by name (str) or by position (int / slice)
        if isinstance(key, str):
            try:
                return self.actions[self.names.index(key)]
            except ValueError:
                raise KeyError(f"no action named {key!r}; names: {self.names}")
        return self.actions[key]

    def __repr__(self):
        return "Preprocessor([\n  " + ",\n  ".join(map(repr, self.actions)) + "\n])"

    def _param(self, key):
        """value of the first action parameter called `key` (None if no action has it)"""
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
        # Audio input bypasses loading, but still needs the sample rate the loader would produce
        if isinstance(x, Audio):
            for a in self.actions:
                if a.source:
                    sr = a.params.get("sample_rate")
                    if sr is not None and x.sample_rate != sr:
                        x = x.resample(
                            sr, resample_type=a.params.get("resample_type") or "soxr_hq"
                        )
        # run the actions in order; each output is the next action's input
        for a in self.actions:
            # loading is skipped when the input is already audio
            if a.source and isinstance(x, Audio):
                continue
            try:
                x = a(x)
            except Exception as exc:
                # say which action failed (and on what), keeping the original error as the cause
                raise PreprocessingError(
                    f"action {a.name!r} failed on input {x if isinstance(x, (str, tuple)) else type(x).__name__}"
                ) from exc
            # optionally keep every intermediate value, for debugging
            if trace:
                outputs[a.name] = x
        return outputs if trace else x

    # --- changing (returns new preprocessors)
    def _index(self, name):
        """position of the action called `name` (KeyError listing the names if missing)"""
        if name not in self.names:
            raise KeyError(f"no action named {name!r}; names: {self.names}")
        return self.names.index(name)

    def replace(self, name, **params):
        """a new preprocessor with some parameters of one action changed"""
        # copy the list, swap in the modified action, and build a new Preprocessor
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
        # augmentations are only wanted during training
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
        # refuse dictionaries from other formats (e.g. legacy preprocessors, see from_legacy_dict)
        if d.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} dictionary (format={d.get('format')!r})")
        return cls([Action.from_dict(a) for a in d["actions"]])

    def save(self, path):
        """save as json (or yaml, if the path ends in .yaml)"""
        path = str(path)
        if path.lower().endswith((".yaml", ".yml")):
            import yaml

            with open(path, "w") as f:
                # round-trip through json first so numpy types become plain values yaml can write
                yaml.dump(
                    json.loads(json.dumps(self.to_dict(), cls=_io.NumpyTypeEncoder)),
                    f,
                    sort_keys=False,
                )
        else:
            # the encoder stores numpy dtypes (e.g. float32) as strings
            with open(path, "w") as f:
                json.dump(self.to_dict(), f, cls=_io.NumpyTypeEncoder, indent=1)

    @classmethod
    def load(cls, path):
        """load a preprocessor saved with `save` (json or yaml, by file extension)"""
        path = str(path)
        with open(path) as f:
            if path.lower().endswith((".yaml", ".yml")):
                import yaml

                d = yaml.safe_load(f)
                # restore numpy dtype strings to dtypes, as for json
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

    Replaces `AudioPreprocessor`.
    """
    actions = [
        # load the clip; ask for sample_duration seconds when the clip gives no end time
        Action(
            load_audio,
            sample_rate=sample_rate,
            duration=sample_duration,
            resample_type=resample_type,
            source=True,
        ),
        # make every clip exactly sample_duration long
        Action(trim_to_duration, duration=sample_duration, extend=extend_short_clips),
    ]
    # optional last step: scale so the loudest sample has this absolute value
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
    # legacy preprocessors keep duration, rate and image size as attributes of the
    # preprocessor, which the new actions take as their own parameters
    attrs = d["attributes"]
    duration, rate = attrs.get("sample_duration"), attrs.get("sample_rate")
    shape = [attrs.get("height"), attrs.get("width")]
    actions = []
    for name, a in d["pipeline"].items():
        # a bypassed action never ran, so it is simply left out
        if a.get("bypass"):
            continue
        cls = a["class"].split(".")[-1]
        params = dict(a["params"])
        aug = a.get("is_augmentation", False)
        # the loader: sample rate and duration now belong to the action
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
        # the trimmer: only the parameter names changed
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
        # spectrogram to image tensor: the output size now comes from the action's `shape`
        elif cls == "SpectrogramToTensor":
            params.pop("return_type", None)
            params["shape"] = shape if any(s is not None for s in shape) else None
            actions.append(Action(spectrogram_to_tensor, name=name, **params))
        # generic actions call a registered function with the same parameters
        elif cls == "Action":
            actions.append(
                Action(a["action_fn"], name=name, augmentation=aug, **params)
            )
        # anything else (overlay, torch transform lists) has no equivalent yet
        else:
            raise NotImplementedError(
                f"legacy action {name!r} of class {a['class']} cannot be converted yet"
            )
    return Preprocessor(actions)
