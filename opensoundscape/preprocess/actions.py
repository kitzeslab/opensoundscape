"""Actions for augmentation and preprocessing pipelines

This module contains Action classes which act as the elements in
Preprocessor pipelines. Action classes have __call__() method that operates on an audio sample,
using the .params dictionary of parameter values.
They take a single sample of a specific type and return the transformed
or augmented sample, which may or may not be the same type as the original.

See the action_functions.py module for functions that can be used to create actions using the Action class.
Pass the Action class any function to the action_fn argument, and pass additional arguments to
set parameters of the Action's .params dictionary.

Note on converting to/from dictionary/json/yaml:
This will break if you use non-built-in preprocessing operations.
However, will work if you provide any custom functions/classes and
decorate them with @register_action_cls or @register_action_fn.
See the docstring of `action_from_dict()` for examples.

See the preprocessor module and Preprocessing tutorial
for details on how to use and create your own actions.
"""

import math
import warnings

import numpy as np
import torch
import torchvision
import pandas as pd
import copy

from opensoundscape.preprocess._utils import get_args, get_reqd_args
from opensoundscape.preprocess.action_functions import (
    ACTION_FN_DICT,
    register_action_fn,
)
from opensoundscape.preprocess import _io as io
from opensoundscape.spectrogram import Spectrogram, MelSpectrogram
from opensoundscape.audio import Audio
from opensoundscape import _dsp, scipy_legacy_spectrogram

ACTION_CLS_DICT = dict()


def list_actions():
    """return list of available Action class keyword strings"""
    return list(ACTION_CLS_DICT.keys())


def register_action_cls(action_cls):
    """add class to ACTION_DICT"""
    # register the model in dictionary
    ACTION_CLS_DICT[io.build_name(action_cls)] = action_cls

    # return the function
    return action_cls


# let's register some functions we might want to use from elsewhere in the code as action functions
# including all public methods of Audio and Spectrogram classes
def register_all_methods(cls, public_only=True):
    for k in cls.__dict__.keys():
        if k.startswith("_") and public_only:
            pass
        attr = getattr(cls, k)
        if callable(attr):
            register_action_fn(attr)


register_all_methods(Audio)
register_all_methods(Spectrogram)
register_all_methods(MelSpectrogram)
register_all_methods(scipy_legacy_spectrogram.Spectrogram)
register_all_methods(scipy_legacy_spectrogram.MelSpectrogram)


def action_from_dict(dict):
    """load an action from a dictionary

    Args:
        dict: dictionary created with Action.to_dict()
            - contains keys 'class', 'params', and other keys for object attributes

    Note: if the dictionary names a 'class' or 'action_fn' that is not
    built-in to OpenSoundscape, you should define the class/action in your code and
    add the decorator @register_action_cls or @register_action_fn

    For instance, if we used the Action class and passed a custom action_fn:
    @register_action_fn
    def my_special_sauce(...):
        ...

    Now we can use action_from_dict() to re-create an action that specifies
    `'action_fn':'__main__.my_special_sauce'`

    Similarly, say we defined a custom class in a module my_utils.py, we add the decorator before
    the class definition:
    @register_action_cls
    class Magic(BaseAction):
        ...

    now we can use action_from_dict() to re-create the class from a dictionary that has
    `'class' : 'my_utils.Magic'`
    """
    action_cls = ACTION_CLS_DICT[dict["class"]]
    return action_cls.from_dict(dict)


@register_action_cls
class BaseAction:
    """Parent class for all Actions (used in Preprocessor pipelines)

    New actions should subclass this class (or Action for pre-wired functionality).
    """

    def __init__(self, is_augmentation=False):
        self.params = pd.Series(dtype="object")
        self.is_augmentation = is_augmentation
        self.bypass = False

    def __repr__(self):
        return (
            f"{'__bypassed__ ' if self.bypass else ''}"
            f"{'Augmentation ' if self.is_augmentation else ''}"
            f"Action with .params: \n{self.params}"
        )

    def __call__(self, x):
        # modifies the sample in-place
        pass

    def set(self, **kwargs):
        # Series.update ignores nan/None values, so we use dictionary.update method
        new_params = dict(self.params)
        new_params.update(kwargs)
        self.params = pd.Series(new_params, dtype=object)

    def get(self, arg):
        return self.params[arg]

    def to_dict(self, ignore_attributes=()):
        """export current attributes and .params to a dictionary

        useful for saving to JSON

        Args:
            ignore_attributes:
                list of str: attributes to not save
                (useful for skipping large objects to reduce memory usage)

        re-load with `.from_dict(dict)`
        """
        # create a dictionary with copies of all attributes except any listed in `ignore_attributes`
        d = {
            copy.deepcopy(k): copy.deepcopy(v)
            for k, v in self.__dict__.items()
            if not k in ignore_attributes
        }
        # note: to_json will fail if params dictionary is not json-able
        d["params"] = d["params"].to_dict()  # pd.Series to dictionary
        # string name of the class, eg "opensoundscape.audio.Audio"
        d["class"] = io.build_name(type(self))
        return d

    @classmethod
    def from_dict(cls, dict):
        """initialize from dictionary created by .to_dict()

        override if subclass should be initialized with any arguments
        """

        instance = cls()

        # set dictionary key:value pairs as attributes
        # handle params and 'class' name as special cases
        for key, value in dict.items():
            if key == "class":
                # this is just the class name as a string
                # which we should generate with build_name() when needed
                pass
            if key == "params":  # dict to series
                value = pd.Series(value, dtype="object")
            # any key-value pairs become attributes
            instance.__setattr__(key, value)

        # instance.bypass = dict["bypass"]
        # instance.is_augmentation = dict["is_augmentation"]
        return instance


@register_action_cls
class Action(BaseAction):
    """Action class for an arbitrary function

    The function must take the sample as the first argument

    Note that this allows two use cases:
    (A) regular function that takes an input object as first argument
        eg. Audio.from_file(path,**kwargs)
    (B) method of a class, which takes 'self' as the first argument,
        eg. Spectrogram.bandpass(self,**kwargs)

    Other arguments are an arbitrary list of kwargs.
    """

    def __init__(self, fn, is_augmentation=False, **kwargs):
        super().__init__()

        self.action_fn = fn
        self.is_augmentation = is_augmentation

        # query action_fn for arguments and default values
        self.params = pd.Series(get_args(self.action_fn), dtype=object)

        # whether the first argument is 'self' or the incoming object,
        # we remove it from the params dict
        self.params = self.params[1:]

        # update self.params with any user-provided parameters
        self.set(**kwargs)

        # make sure all required args are given (skipping the first, which will be provided by go)
        unmatched_reqd_args = set(get_reqd_args(self.action_fn)[1:]) - set(
            list(kwargs.keys())
        )

        assert unmatched_reqd_args == set(
            []
        ), f"These required arguments were not provided: {unmatched_reqd_args}"

    def __repr__(self):
        return (
            f"{'__bypassed__' if self.bypass else ''}"
            f"{'Augmentation ' if self.is_augmentation else ''}"
            f"Action calling {self.action_fn}, "
            f"with .params: \n{self.params}"
        )

    def __call__(self, sample, **kwargs):
        # the syntax is the same regardless of whether
        # first argument is "self" (for a class method) or not
        # we pass self.params to kwargs along with any additional kwargs

        # only pass (and get back) the data of the sample to the action function
        # to use other attributes of sample.data, write another class and override
        # this __call__ method, for example:
        # def __call__(self, sample, **kwargs):
        #   self.action_fn(sample, **dict(self.params, **kwargs))

        # we modify the sample in-place and don't return anything
        sample.data = self.action_fn(sample.data, **dict(self.params, **kwargs))

    def to_dict(self, ignore_attributes=()):
        """export current attributes and .params to a dictionary

        useful for saving to JSON

        re-load with `.from_dict(dict)`
        """
        d = super().to_dict(ignore_attributes=ignore_attributes)
        d["action_fn"] = io.build_name(self.action_fn)
        return d

    @classmethod
    def from_dict(cls, dict):
        """initialize from dictionary created by .to_dict()"""
        instance = cls(
            fn=ACTION_FN_DICT[dict["action_fn"]],
            is_augmentation=dict["is_augmentation"],
            **dict["params"],
        )
        # set any other attributes stored as key:value pairs in the dict
        for key, value in dict.items():
            if key in ("class", "action_fn", "params", "is_augmentation"):
                continue
            # dictionary key-value pairs become attributes
            instance.__setattr__(key, value)
        return instance


@register_action_cls
class AudioToSamplesTensor(BaseAction):
    """extract Audio.samples to a PyTorch tensor and add channel dimensions"""

    def __call__(self, sample, **kwargs):
        sample.data = torch.from_numpy(sample.data.samples).unsqueeze(0)


@register_action_cls
class AudioClipLoader(Action):
    """Action to load clips from an audio file

    Loads an audio file or part of a file to an Audio object.
    Will load entire audio file if sample.start_time and sample.duration are None.
    If sample.start_time and sample.duration are provided, loads the audio only in the
    specified interval.

    see Audio.from_file() for documentation.

    Args:
        see Audio.from_file()
    """

    def __init__(self, out_of_bounds_mode="ignore", **kwargs):
        if "fn" in kwargs:
            kwargs.pop("fn")
        super().__init__(
            fn=Audio.from_file, out_of_bounds_mode=out_of_bounds_mode, **kwargs
        )
        # warn user that "offset", "duration", "sample_rate" parameters will be ignored since they are provided by sample attributes
        if any(k in kwargs for k in ["offset", "duration", "sample_rate"]):
            warnings.warn(
                """'offset', 'duration', and 'sample_rate' parameters will be ignored since
                they are provided by sample.start_time, sample.duration, and sample.sample_rate
                attributes, respectively, during sample preprocessing."""
            )
        # these params are provided by sample.start_time and sample.duration
        self.params = self.params.drop(["offset", "duration", "sample_rate"])

    def __call__(self, sample, **kwargs):
        offset = 0 if sample.start_time is None else sample.start_time
        duration = sample.duration
        sr = sample.sample_rate
        sample.data = self.action_fn(
            sample.data,
            offset=offset,
            duration=duration,
            sample_rate=sr,
            **dict(self.params, **kwargs),
        )


@register_action_cls
class AudioToTensor(BaseAction):
    def __call__(self, sample, **kwargs):
        """convert sample.data from Audio to Tensor

        Args:
            sample: AudioSample with .data=Audio object
            **kwargs: ignored

        Effects:
            updates sample.data to be a torch.Tensor
        """
        sample.data = torch.tensor(sample.data.samples)


@register_action_cls
class AudioTrim(Action):
    """Action to trim/extend audio to desired length

    Args:
        see actions.trim_audio()
    """

    def __init__(self, **kwargs):
        if "fn" in kwargs:
            kwargs.pop("fn")
        super().__init__(fn=trim_audio, **kwargs)

    def __call__(self, sample, **kwargs):
        self.action_fn(sample, **dict(self.params, **kwargs))


@register_action_fn
def trim_audio(sample, target_duration, extend=True, random_trim=False, tol=1e-10):
    """trim audio clips from t=0 or random position (Audio -> Audio)

    Trims an audio file to desired length.

    Allows audio to be trimmed from start or from a random time

    Optionally extends audio shorter than clip_length to sample.duration by
    appending silence.

    Args:
        sample: AudioSample with .data=Audio object, .duration as sample duration
        target_duration: length of resulting clip in seconds. If None,
            no trimming is performed.
        extend: if True, clips shorter than sample.duration are
            extended with silence to required length [Default: True]
        random_trim: if True, chooses a random segment of length sample.duration
            from the input audio. If False, the file is trimmed from 0 seconds
            to sample.duration seconds. [Default: False]
        tol: tolerance for considering a clip to be long enough (sec),
            when raising an error for short clips [Default: 1e-6]

    Effects:
        Updates the sample's .data, .start_time, and .duration attributes
    """

    if target_duration is None:
        return

    audio = sample.data

    if len(audio.samples) == 0:
        raise ValueError("recieved zero-length audio")

    # input audio is not as long as desired length
    if extend:  # extend clip sith silence
        audio = audio.extend_to(target_duration)
    else:
        if audio.duration + tol < target_duration:
            raise ValueError(
                f"the length of the original file ({audio.duration} "
                f"sec) was less than the length to extract "
                f"({target_duration} sec). To extend short "
                f"clips, use extend=True"
            )
    if random_trim:
        # uniformly randomly choose clip time from full audio
        # such that a full-length clip can be extracted
        extra_time = audio.duration - target_duration
        start_time = np.random.uniform() * extra_time
    else:
        start_time = 0

    end_time = start_time + target_duration
    audio = audio.trim(start_time, end_time)

    # update the sample in-place
    sample.data = audio
    # retain original start_time and duration so that we know what audio was _loaded_ from the file
    # if sample.start_time is None:
    #     sample.start_time = start_time
    # else:
    #     sample.start_time += start_time
    # sample.duration = target_duration


@register_action_cls
class SpectrogramToTensor(Action):
    """Action to create Tesnsor of desired shape from Spectrogram

    calls .to_image on sample.data, which should be type Spectrogram

    **kwargs are passed to Spectrogram.to_image()

    """

    def __init__(self, fn=Spectrogram.to_image, is_augmentation=False, **kwargs):
        kwargs.update(dict(return_type="torch"))  # return a tensor, not PIL.Image
        if "fn" in kwargs:
            kwargs.pop("fn")
        super().__init__(fn, is_augmentation, **kwargs)

    def __call__(self, sample, **kwargs):
        """converts sample.data from Spectrogram to Tensor"""
        # sample.data must be Spectrogram object
        # sample should have attributes: height, width, channels
        # use info from sample for desired shape and n channels
        kwargs.update(shape=[sample.height, sample.width], channels=sample.channels)
        sample.data = self.action_fn(sample.data, **dict(self.params, **kwargs))


@register_action_cls
class TorchTransforms(BaseAction):
    """Action to apply torchvision transforms to sample

    Args:
        transforms: list of torchvision transform objects to apply in sequence
            see https://pytorch.org/vision/stable/transforms.html
            and https://pytorch.org/audio/stable/transforms.html
    """

    def __init__(self, transforms):
        super().__init__()
        self.transforms = transforms

    @property
    def transforms(self):
        return self._sequential_transforms

    @transforms.setter
    def transforms(self, value):
        """convert list of transforms to nn.Sequential object"""
        if isinstance(value, torch.nn.Sequential):
            self._sequential_transforms = value
        else:
            self._sequential_transforms = torch.nn.Sequential(*value)

    def __call__(self, sample):
        sample.data = self.transforms(sample.data)
        return sample

    def to_dict(self, ignore_attributes=()):
        """export the composed transforms and their parameters to a dictionary

        useful for saving to JSON

        Will fail if any of the transforms or their parameters are not serializable.
        """
        d = super().to_dict(
            ignore_attributes=ignore_attributes
            + ("transforms", "_sequential_transforms")
        )
        try:
            d["transforms"] = [
                serialize_transform(t) for t in self.transforms.children()
            ]
        except Exception as e:
            raise ValueError(f"Could not serialize torch transforms") from e

        return d

    @classmethod
    def from_dict(cls, dict):
        """initialize from dictionary created by .to_dict()"""
        try:
            transforms = [
                deserialize_transform(t_dict) for t_dict in dict["transforms"]
            ]
        except Exception as e:
            raise ValueError(f"Could not deserialize torch transforms") from e

        return cls(transforms=transforms)


class TorchSpectrogram(torch.nn.Module):
    """Power (or magnitude/complex) spectrogram of a waveform tensor, using torch.stft

    A drop-in replacement for `torchaudio.transforms.Spectrogram` (which is no longer a
    dependency); the same arguments and results. Works on tensors of shape (..., time) and
    returns (..., freq, time) with freq = n_fft // 2 + 1. Can be exported to ONNX.

    Args:
        n_fft: size of the FFT
        win_length: window length in samples [default: n_fft]
        hop_length: samples between windows [default: win_length // 2]
        pad: samples of zero padding added to both ends before the STFT
        window_fn: function that takes a number of samples and returns a window tensor
        power: exponent of the magnitude; 1 for magnitude, 2 for power, None for the complex STFT
        normalized: False, True/"window" (divide by the window's L2 norm) or "frame_length"
        wkwargs: dictionary of keyword arguments for window_fn
        center: if True, pad both ends so windows are centered on `hop_length` multiples
            (the OpenSoundscape convention is center=False, which does not pad and
            does not create extra columns)
        pad_mode: padding mode if center=True
        onesided: if True, return only the non-redundant half of the spectrum
    """

    def __init__(
        self,
        n_fft=400,
        win_length=None,
        hop_length=None,
        pad=0,
        window_fn=torch.hann_window,
        power=2.0,
        normalized=False,
        wkwargs=None,
        center=True,
        pad_mode="reflect",
        onesided=True,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length if win_length is not None else n_fft
        self.hop_length = hop_length if hop_length is not None else self.win_length // 2
        window = (
            window_fn(self.win_length)
            if wkwargs is None
            else window_fn(self.win_length, **wkwargs)
        )
        self.register_buffer("window", window)
        self.pad = pad
        self.power = power
        self.normalized = normalized
        self.center = center
        self.pad_mode = pad_mode
        self.onesided = onesided
        if isinstance(normalized, str):
            if normalized not in ("frame_length", "window"):
                raise ValueError(f"Invalid normalized parameter: {normalized}")
            self._frame_length_norm = normalized == "frame_length"
            self._window_norm = normalized == "window"
        elif isinstance(normalized, bool):
            self._frame_length_norm, self._window_norm = False, normalized
        else:
            raise TypeError("normalized must be a bool or a str")

    def forward(self, waveform):
        """waveform: tensor with shape (..., time); returns tensor with shape (..., freq, time)"""
        if self.pad > 0:
            waveform = torch.nn.functional.pad(
                waveform, (self.pad, self.pad), "constant"
            )

        # pack batch
        shape = waveform.size()
        waveform = waveform.reshape(-1, shape[-1])

        spec_f = torch.stft(
            input=waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=self.center,
            pad_mode=self.pad_mode,
            normalized=self._frame_length_norm,
            onesided=self.onesided,
            return_complex=True,
        )

        # unpack batch
        spec_f = spec_f.reshape(shape[:-1] + spec_f.shape[-2:])

        if self._window_norm:
            spec_f = spec_f / self.window.pow(2.0).sum().sqrt()
        if self.power is not None:
            if self.power == 1.0:
                return spec_f.abs()
            return spec_f.abs().pow(self.power)
        return spec_f


class MelScale(torch.nn.Module):
    """Convert a linear-frequency spectrogram to a mel-frequency spectrogram

    A drop-in replacement for `torchaudio.transforms.MelScale` (which is no longer a
    dependency) that also saves the `n_stft` attribute so that it can be re-loaded
    from a dictionary with the correct value.

    Args:
        n_mels: number of mel bands
        sample_rate: sample rate of the audio (Hz)
        f_min: lowest frequency (Hz)
        f_max: highest frequency (Hz) [default: sample_rate // 2]
        n_stft: number of frequency bins of the input spectrogram (n_fft // 2 + 1)
        norm: None or "slaney" (divide each triangular filter by its width)
        mel_scale: "htk" or "slaney"
    """

    def __init__(
        self,
        n_mels=128,
        sample_rate=16000,
        f_min=0.0,
        f_max=None,
        n_stft=201,
        norm=None,
        mel_scale="htk",
    ):
        super().__init__()
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.f_max = f_max if f_max is not None else float(sample_rate // 2)
        self.f_min = f_min
        self.n_stft = n_stft
        self.norm = norm
        self.mel_scale = mel_scale

        if f_min > self.f_max:
            raise ValueError(f"Require f_min: {f_min} <= f_max: {self.f_max}")

        fb = _dsp.mel_filterbank(
            n_freqs=n_stft,
            f_min=self.f_min,
            f_max=self.f_max,
            n_mels=n_mels,
            sample_rate=sample_rate,
            mel_scale=mel_scale,
            norm=norm,
        )
        self.register_buffer("fb", torch.from_numpy(fb).float())

    def forward(self, specgram):
        """specgram: tensor with shape (..., freq, time); returns (..., n_mels, time)"""
        # (..., time, freq) dot (freq, n_mels) -> (..., n_mels, time)
        return torch.matmul(specgram.transpose(-1, -2), self.fb).transpose(-1, -2)


class TorchAmplitudeToDB(torch.nn.Module):
    """Convert a power or amplitude spectrogram tensor to decibels

    A drop-in replacement for `torchaudio.transforms.AmplitudeToDB` (which is no longer a
    dependency).

    Args:
        stype: "power" (10*log10) or "magnitude" (20*log10)
        top_db: if not None, clip values more than `top_db` below the maximum of each
            sample (a positive number, e.g. 80)
    """

    def __init__(self, stype="power", top_db=None):
        super().__init__()
        self.stype = stype
        if top_db is not None and top_db < 0:
            raise ValueError("top_db must be positive value")
        self.top_db = top_db
        self.multiplier = 10.0 if stype == "power" else 20.0
        self.amin = 1e-10
        self.ref_value = 1.0
        self.db_multiplier = math.log10(max(self.amin, self.ref_value))

    def forward(self, x):
        x_db = self.multiplier * torch.log10(torch.clamp(x, min=self.amin))
        x_db = x_db - self.multiplier * self.db_multiplier

        if self.top_db is not None:
            # expand batch: (..., channels, height, width) -> (n, channels, height, width)
            shape = x_db.size()
            packed_channels = shape[-3] if x_db.dim() > 2 else 1
            x_db = x_db.reshape(-1, packed_channels, shape[-2], shape[-1])
            x_db = torch.max(
                x_db, (x_db.amax(dim=(-3, -2, -1)) - self.top_db).view(-1, 1, 1, 1)
            )
            x_db = x_db.reshape(shape)
        return x_db


import inspect


def serialize_transform(transform):
    """
    Convert a torchvision/torchaudio transform object into a JSON-serializable dict.
    """
    cls = transform.__class__
    params = {}

    # Try to extract the constructor arguments (safe for most TorchVision/Audio transforms)
    sig = inspect.signature(cls.__init__)
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if hasattr(transform, name):
            value = getattr(transform, name)
            # Convert tensors, enums, etc. to JSON-friendly types
            if hasattr(value, "tolist"):
                value = value.tolist()
            params[name] = value

    return {"module": cls.__module__, "class": cls.__name__, "params": params}


def _legacy_torchaudio_classes():
    """transforms formerly imported from torchaudio, which are now defined in this module"""
    return {
        "Spectrogram": TorchSpectrogram,
        "MelScale": MelScale,
        "AmplitudeToDB": TorchAmplitudeToDB,
    }


def deserialize_transform(transform_dict):
    """
    Recreate a transform from a serialized dict.

    Transforms saved with a `torchaudio.transforms` class path (before torchaudio was
    removed as a dependency) are re-created with the equivalent classes in this module.
    """
    module_name = transform_dict["module"]
    class_name = transform_dict["class"]
    params = transform_dict["params"]

    if (
        module_name == "torchaudio" or module_name.startswith("torchaudio.")
    ) and class_name in _legacy_torchaudio_classes():
        cls = _legacy_torchaudio_classes()[class_name]
        # drop any saved parameters that the equivalent class does not take
        accepted = inspect.signature(cls.__init__).parameters
        params = {k: v for k, v in params.items() if k in accepted}
        return cls(**params)

    # Dynamically import module and class
    module = __import__(module_name, fromlist=[class_name])
    cls = getattr(module, class_name)
    return cls(**params)


import torch


class TorchCropFreq(torch.nn.Module):

    # note: only for linear frequency spectrograms
    # for MelSpectrograms, specify f_min and f_max during MelSpectrogram creation
    def __init__(self, f_min, f_max, sample_rate, n_fft):
        super().__init__()
        self.f_min = f_min
        self.f_max = f_max
        self.sample_rate = sample_rate
        self.n_fft = n_fft

    def forward(self, tensor):
        freq_res = self.sample_rate / self.n_fft
        min_bin = int(self.f_min / freq_res)
        max_bin = int(self.f_max / freq_res)
        return torchvision.transforms.functional.crop(
            tensor, min_bin, 0, max_bin - min_bin, tensor.shape[-1]
        )
