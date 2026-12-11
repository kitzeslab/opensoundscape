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
    """split a clip specification into its parts

    Args:
        clip: a path (str or Path), a tuple `(file,)`, `(file, start)` or `(file, start, end)`,
            or a row of a clip table (a pandas Series whose name is `(file, start, end)`)

    Returns:
        tuple `(file, start, end)`: file is a str, start is a float in seconds (0.0 if not
        given), end is a float in seconds or None if not given
    """
    # a path alone means the whole file, starting at 0 seconds
    if isinstance(clip, (str, Path)):
        return str(clip), 0.0, None
    # for a row of a clip table (a pandas Series), use its (file, start, end) index label
    if hasattr(clip, "name") and isinstance(clip.name, tuple):
        clip = clip.name
    # unpack (file,), (file, start) or (file, start, end), defaulting a missing start to 0
    # and a missing end to None (meaning: not specified)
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
    """load a clip of an audio file as an `Audio` object

    Returns:
        Audio object containing the clip, resampled to `sample_rate` if given

    Args:
        clip: a path, `(file, start)`, or `(file, start, end)`. The clip's length is `end - start`
            when `end` is given, else `duration`, else the rest of the file.
        sample_rate: resample to this rate (None keeps the file's rate)
        duration: length in seconds used when the clip has no end time
        resample_type, dtype, out_of_bounds_mode: see `Audio.from_file`
    """
    file, start, end = _parse_clip(clip)
    # decide how many seconds to load: the clip's end - start if the clip has an end,
    # otherwise `duration` (None means the rest of the file)
    length = duration if end is None else end - start
    # load just that segment of the file, resampled to sample_rate (metadata is not
    # parsed because preprocessing does not use it and it is slow)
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
        audio: an Audio object
        duration: length in seconds of the output audio (None returns the audio unchanged)
        extend: if True, shorter audio is extended with silence; if False it raises a ValueError
        random_start: if True, take a random segment of the audio (data augmentation)
        tol: tolerance in seconds for deciding that audio is long enough

    Returns:
        Audio object of length `duration`
    """
    # no target length requested: return the audio unchanged
    if duration is None:
        return audio
    if len(audio.samples) == 0:
        raise ValueError("received zero-length audio")
    if extend:
        # add silence to the end if the audio is shorter than the target duration
        audio = audio.extend_to(duration)
    elif audio.duration + tol < duration:
        # silence padding is not allowed, so raise an error if the audio is too short
        raise ValueError(
            f"audio is {audio.duration} sec but {duration} sec are required "
            "(use extend=True to extend short clips with silence)"
        )
    # choose the start time of the segment to keep: a random time that still leaves
    # `duration` seconds (augmentation), or the beginning of the audio (prediction)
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
        # keep the source clips as plain paths or (file, start, end) tuples, which can
        # be saved to json
        self.sources = [
            str(s) if isinstance(s, (str, Path)) else tuple(s) for s in sources
        ]
        if len(self.sources) == 0:
            raise ValueError("Overlay needs at least one source clip")
        self.weight = weight
        self.prob = prob

    def __call__(self, audio):
        """mix a random background clip into `audio`

        Args:
            audio: an Audio object

        Returns:
            a new Audio object with the same duration and sample rate (the input audio itself if
            no overlay was applied, which happens with probability `1 - prob`)
        """
        # only overlay with probability `prob`; otherwise return the audio unchanged
        if np.random.uniform() >= self.prob:
            return audio
        # choose a random clip from the sources to mix in
        file, start, end = _parse_clip(
            self.sources[np.random.randint(len(self.sources))]
        )
        # load the chosen clip at the same sample rate as the main audio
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
        # (n = common length, in case resampling made the two differ by a sample)
        n = min(len(audio.samples), len(other.samples))
        mixed = (1 - w) * audio.samples[:n] + w * other.samples[:n]
        # return the mixture as a new Audio, keeping the original sample rate and dtype
        return Audio(mixed.astype(audio.samples.dtype), audio.sample_rate)

    def get_config(self):
        """the settings of this object as a JSON-friendly dict (saved with a preprocessor)"""
        # settings saved with a preprocessor, from which from_config re-creates this object
        return dict(sources=self.sources, weight=self.weight, prob=self.prob)

    @classmethod
    def from_config(cls, config):
        """re-create an Overlay from the dict returned by `get_config()`"""
        return cls(**config)


def spectrogram_to_tensor(spectrogram, shape=None, channels=1, **kwargs):
    """convert a Spectrogram to an image as a torch tensor (needs torch)

    Args:
        spectrogram: a Spectrogram object
        shape: `(height, width)` of the output image; None keeps the spectrogram's own size
        channels: number of image channels (the spectrogram is copied across channels)
        **kwargs: other arguments of `Spectrogram.to_image` (e.g. `invert`, `range`)

    Returns:
        torch.Tensor of shape (channels, height, width)
    """
    # convert to a tensor image of size shape=(height, width); None keeps the spectrogram's size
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
    """find a function or class from its dotted name

    Args:
        name: a name registered in `ACTION_FN_DICT`, or an importable dotted path such as
            "opensoundscape.audio.Audio.normalize"

    Returns:
        the function, method or class (ValueError if it cannot be found)
    """
    # first check the registry of built-in actions (including all Audio/Spectrogram methods)
    if name in ACTION_FN_DICT:
        return ACTION_FN_DICT[name]
    # otherwise find it by importing: split "a.b.Class.method" into the module ("a.b")
    # and the attribute path ("Class.method"), trying the longest module path first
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
    """whether `fn` is a callable object that carries its own settings

    Returns:
        True for instances of classes with a `__call__` method (such as `Overlay`);
        False for functions, methods and classes
    """
    return not isinstance(fn, (type,)) and not inspect.isroutine(fn)


def _default_params(fn):
    """read the arguments of an action function (other than the first, which is the data)

    Args:
        fn: the function or method of an action

    Returns:
        tuple `(defaults, required)`: `defaults` is a dict of {argument name: default value} for
        arguments that have a default, and `required` is a set of the names of arguments
        without one. `*args` and `**kwargs` are ignored. Both are empty if the signature of
        `fn` cannot be read.
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}, set()
    # skip the first argument: it receives the incoming data (or is `self` for methods)
    params = list(sig.parameters.values())[1:]
    defaults, required = {}, set()
    for p in params:
        # skip *args and **kwargs, which are not named parameters
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        # sort the rest into required arguments (no default) and arguments with defaults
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
            # objects carry their own settings, so there is no signature to check:
            # keep only the extra call arguments the user passed
            self.params = dict(params)
        else:
            # check the user's keyword arguments against fn's signature (at creation time,
            # not halfway through a dataset): find the arguments fn accepts, and any
            # that the user passed but fn does not have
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
            # raise an error for misspelled/unsupported arguments (unless fn takes **kwargs,
            # which accepts any name)
            if unknown and not has_var_kw:
                raise TypeError(
                    f"{self._fn_label(fn)} has no argument(s) {sorted(unknown)}"
                )
            # raise an error if an argument that has no default was not provided
            missing = required - set(params)
            if missing:
                raise TypeError(
                    f"{self._fn_label(fn)} requires argument(s) {sorted(missing)}"
                )
            # store all parameters: fn's defaults, overridden by the user's values. Saving the
            # defaults means a saved preprocessor does not change if a default changes later
            self.params = {**defaults, **params}
        # name used to refer to this action within a Preprocessor
        self.name = name or self._fn_label(fn)

    @staticmethod
    def _fn_label(fn):
        return getattr(fn, "__name__", type(fn).__name__)

    def __call__(self, x):
        """apply this action's function to `x` and return the result"""
        # run fn on the incoming data, with the stored parameters as keyword arguments
        return self.fn(x, **self.params)

    def replace(self, **params):
        """a copy of this action with some parameters changed

        Example:
            action = Action(some_function, param1=1, param2=2)
            new_action = action.replace(param1=3)
        """
        # make a copy with updated parameters (the original action is left unchanged)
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
        """describe this action as a JSON-friendly dict, from which `from_dict` re-creates it

        Returns:
            dict with keys name, augmentation, source, fn (the importable name of the function
            or class), params, and config (only for callable objects)

        Raises:
            ValueError if the function is a lambda or locally defined, or an object lacks
            `get_config()`
        """
        fn = self.fn
        d = dict(name=self.name, augmentation=self.augmentation, source=self.source)
        if _is_stateful_object(fn):
            # callable objects are saved as their class name plus get_config(); raise an error
            # if the object cannot describe its settings
            if not hasattr(fn, "get_config"):
                raise ValueError(
                    f"action {self.name!r}: objects used as actions need get_config() and "
                    "from_config() to be saved"
                )
            d["fn"] = _io.build_name(fn)
            d["config"] = fn.get_config()
        else:
            # raise an error for lambdas and locally defined functions: they have no importable
            # name, so they could not be found again when the preprocessor is loaded
            # (otherwise save the function's importable dotted name)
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
        """re-create an Action from the dict returned by `to_dict()`"""
        fn = _resolve(d["fn"])
        # if the action was saved from a callable object, re-create the object from its
        # saved settings; otherwise fn is the function itself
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
        # store the actions as a tuple so the list cannot be modified after creation
        self.actions = tuple(actions)
        # raise an error if two actions share a name, since names are how actions are
        # looked up for replace/insert/remove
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
        """list of the action names, in order"""
        return [a.name for a in self.actions]

    def __len__(self):
        return len(self.actions)

    def __iter__(self):
        return iter(self.actions)

    def __getitem__(self, key):
        # look up an action by name (str), or by position (int or slice)
        if isinstance(key, str):
            try:
                return self.actions[self.names.index(key)]
            except ValueError:
                raise KeyError(f"no action named {key!r}; names: {self.names}")
        return self.actions[key]

    def __repr__(self):
        return "Preprocessor([\n  " + ",\n  ".join(map(repr, self.actions)) + "\n])"

    def _param(self, key):
        """value of the first action parameter called `key`, or None if no action has one"""
        for a in self.actions:
            if key in a.params:
                return a.params[key]
        return None

    @property
    def sample_rate(self):
        """target sample rate (Hz), from the first action that has a `sample_rate` parameter;
        None if there is none"""
        return self._param("sample_rate")

    @property
    def sample_duration(self):
        """length in seconds of the output audio, from the action named "trim_to_duration";
        None if there is no such action"""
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

        Returns:
            the output of the last action; or, if `trace=True`, a dict {action name: output}

        Raises:
            PreprocessingError if any action fails (the original error is the `__cause__`)
        """
        outputs = {}
        # if the input is already Audio, resample it to the rate that the loading action
        # would have produced (the loading action itself is skipped below)
        if isinstance(x, Audio):
            for a in self.actions:
                if a.source:
                    sr = a.params.get("sample_rate")
                    if sr is not None and x.sample_rate != sr:
                        x = x.resample(
                            sr, resample_type=a.params.get("resample_type") or "soxr_hq"
                        )
        # apply the actions in order, passing each action's output to the next
        for a in self.actions:
            # skip the loading action if the input is already Audio
            if a.source and isinstance(x, Audio):
                continue
            try:
                x = a(x)
            except Exception as exc:
                # re-raise as a PreprocessingError naming the failed action and its input,
                # keeping the original exception as the cause
                raise PreprocessingError(
                    f"action {a.name!r} failed on input {x if isinstance(x, (str, tuple)) else type(x).__name__}"
                ) from exc
            # if tracing, record this action's output under the action's name
            if trace:
                outputs[a.name] = x
        return outputs if trace else x

    # --- changing (returns new preprocessors)
    def _index(self, name):
        """position (int) of the action called `name`; raises KeyError listing the valid names"""
        if name not in self.names:
            raise KeyError(f"no action named {name!r}; names: {self.names}")
        return self.names.index(name)

    def replace(self, name, **params):
        """a new Preprocessor in which some parameters of one action are changed

        Args:
            name: name of the action to modify
            **params: new values of the action's parameters

        Returns:
            new Preprocessor (this one is not modified)
        """
        # new Preprocessor in which the named action has updated parameters
        i = self._index(name)
        acts = list(self.actions)
        acts[i] = acts[i].replace(**params)
        return Preprocessor(acts)

    def replace_action(self, name, action):
        """a new Preprocessor with the action called `name` replaced by another `Action`"""
        acts = list(self.actions)
        acts[self._index(name)] = action
        return Preprocessor(acts)

    def insert_after(self, name, action):
        """a new Preprocessor with `action` inserted right after the action called `name`"""
        acts = list(self.actions)
        acts.insert(self._index(name) + 1, action)
        return Preprocessor(acts)

    def insert_before(self, name, action):
        """a new Preprocessor with `action` inserted right before the action called `name`"""
        acts = list(self.actions)
        acts.insert(self._index(name), action)
        return Preprocessor(acts)

    def remove(self, name):
        """a new Preprocessor without the action called `name`"""
        acts = list(self.actions)
        del acts[self._index(name)]
        return Preprocessor(acts)

    def without_augmentations(self):
        """a new Preprocessor without the actions flagged `augmentation=True`

        Use it for prediction and validation, where data should not be augmented.
        """
        # keep only the actions that are not flagged as augmentations
        return Preprocessor([a for a in self.actions if not a.augmentation])

    # --- serialization
    def to_dict(self):
        """describe this preprocessor as a JSON-friendly dict, from which `from_dict` re-creates it

        Raises:
            ValueError if an action cannot be saved (lambda or locally defined function)
        """
        return dict(
            format=FORMAT,
            version=FORMAT_VERSION,
            actions=[a.to_dict() for a in self.actions],
        )

    @classmethod
    def from_dict(cls, d):
        """re-create a Preprocessor from the dict returned by `to_dict()`"""
        # raise an error for dictionaries that are not saved Preprocessors
        # (legacy 0.13 preprocessors are converted with from_legacy_dict instead)
        if d.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} dictionary (format={d.get('format')!r})")
        return cls([Action.from_dict(a) for a in d["actions"]])

    def save(self, path):
        """save this preprocessor to a file

        Args:
            path: file path; the format is yaml if it ends in .yaml or .yml, otherwise json
        """
        path = str(path)
        if path.lower().endswith((".yaml", ".yml")):
            import yaml

            with open(path, "w") as f:
                # convert numpy dtypes etc. to plain values, which yaml can write
                yaml.dump(
                    json.loads(json.dumps(self.to_dict(), cls=_io.NumpyTypeEncoder)),
                    f,
                    sort_keys=False,
                )
        else:
            # write json; numpy dtypes such as float32 are stored as strings
            with open(path, "w") as f:
                json.dump(self.to_dict(), f, cls=_io.NumpyTypeEncoder, indent=1)

    @classmethod
    def load(cls, path):
        """load a preprocessor from a file written by `save`

        Args:
            path: file path (.json, or .yaml/.yml)

        Returns:
            Preprocessor
        """
        path = str(path)
        with open(path) as f:
            if path.lower().endswith((".yaml", ".yml")):
                import yaml

                d = yaml.safe_load(f)
                # convert the stored dtype strings back to numpy dtypes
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
    """create a Preprocessor that loads a clip as fixed-length audio

    The actions are: load and resample, trim or extend to `sample_duration`, and optionally
    peak-normalize. Replaces `AudioPreprocessor`.

    Args:
        sample_duration: length in seconds of the output audio
        sample_rate: sample rate (Hz) to resample to; None keeps the file's rate
        extend_short_clips: if True, shorter clips are extended with silence; if False they
            raise an error
        resample_type: resampling method, see `Audio.resample`
        peak_level: if not None, scale the audio so its largest absolute sample is this value

    Returns:
        Preprocessor with actions "load_audio", "trim_to_duration" (and "normalize")
    """
    actions = [
        # load the clip (sample_duration seconds, unless the clip has its own end time)
        Action(
            load_audio,
            sample_rate=sample_rate,
            duration=sample_duration,
            resample_type=resample_type,
            source=True,
        ),
        # trim or extend the audio to be exactly sample_duration long
        Action(trim_to_duration, duration=sample_duration, extend=extend_short_clips),
    ]
    # optionally scale the audio so its largest absolute sample equals peak_level
    if peak_level is not None:
        actions.append(Action(Audio.normalize, name="normalize", peak_level=peak_level))
    return Preprocessor(actions)


# ---------------------------------------------------------------------------------------------
# converting saved legacy preprocessors
# ---------------------------------------------------------------------------------------------
def from_legacy_dict(d):
    """convert a preprocessor saved by opensoundscape 0.13 into a `Preprocessor`

    Supports the built-in actions of `AudioPreprocessor` and `SpectrogramPreprocessor`, and any
    legacy `Action` that calls a registered function. Bypassed actions are dropped.

    Args:
        d: dict created by the legacy `BasePreprocessor.to_dict()` (e.g. loaded from the
            json file written by its `save_json`)

    Returns:
        the equivalent `Preprocessor`

    Raises:
        NotImplementedError for actions that have no equivalent yet (overlay, torch transform lists)
    """
    # legacy preprocessors store duration, sample rate and image size on the preprocessor;
    # here they are passed to the actions that need them
    attrs = d["attributes"]
    duration, rate = attrs.get("sample_duration"), attrs.get("sample_rate")
    shape = [attrs.get("height"), attrs.get("width")]
    actions = []
    for name, a in d["pipeline"].items():
        # leave out bypassed actions, which were switched off
        if a.get("bypass"):
            continue
        cls = a["class"].split(".")[-1]
        params = dict(a["params"])
        aug = a.get("is_augmentation", False)
        # audio loading action -> load_audio with the preprocessor's rate and duration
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
        # trim/extend action -> trim_to_duration (same settings under new names)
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
        # spectrogram-to-tensor action -> spectrogram_to_tensor, with the image size as `shape`
        elif cls == "SpectrogramToTensor":
            params.pop("return_type", None)
            params["shape"] = shape if any(s is not None for s in shape) else None
            actions.append(Action(spectrogram_to_tensor, name=name, **params))
        # generic action -> Action calling the same function with the same parameters
        elif cls == "Action":
            actions.append(
                Action(a["action_fn"], name=name, augmentation=aug, **params)
            )
        # any other kind of action (overlay, torch transform lists) cannot be converted yet
        else:
            raise NotImplementedError(
                f"legacy action {name!r} of class {a['class']} cannot be converted yet"
            )
    return Preprocessor(actions)
