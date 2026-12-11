"""Torch-dependent actions (tensor conversion, torchvision transforms, torch spectrogram modules)

Split from `opensoundscape.preprocess.actions` so that the audio-only pipeline works without
PyTorch. The classes keep `__module__ == "opensoundscape.preprocess.actions"` so that saved
preprocessors and pickles that name them there still load; `actions` forwards attribute access here.
"""

import inspect
import math
import warnings

import numpy as np
import torch
import torchvision

from opensoundscape import _dsp
from opensoundscape.preprocess.actions import BaseAction, register_action_cls


@register_action_cls
class AudioToSamplesTensor(BaseAction):
    """extract Audio.samples to a PyTorch tensor and add channel dimensions"""

    def __call__(self, sample, **kwargs):
        sample.data = torch.from_numpy(sample.data.samples).unsqueeze(0)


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
        # store the settings, with torchaudio's defaults for window and hop length
        self.n_fft = n_fft
        self.win_length = win_length if win_length is not None else n_fft
        self.hop_length = hop_length if hop_length is not None else self.win_length // 2
        window = (
            window_fn(self.win_length)
            if wkwargs is None
            else window_fn(self.win_length, **wkwargs)
        )
        # the window is a buffer so that it moves with the module (e.g. to a GPU)
        self.register_buffer("window", window)
        self.pad = pad
        self.power = power
        self.normalized = normalized
        self.center = center
        self.pad_mode = pad_mode
        self.onesided = onesided
        # decode `normalized` into two flags: normalize by frame length (done inside torch.stft)
        # or by the window's L2 norm (done after the STFT in forward)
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
        """compute the spectrogram

        Args:
            waveform: tensor with shape (..., time)

        Returns:
            tensor with shape (..., freq, time): power/magnitude (real), or complex if power=None
        """
        # optionally pad the ends with zeros
        if self.pad > 0:
            waveform = torch.nn.functional.pad(
                waveform, (self.pad, self.pad), "constant"
            )

        # pack batch: torch.stft takes (batch, time)
        shape = waveform.size()
        waveform = waveform.reshape(-1, shape[-1])

        # short-time Fourier transform (complex)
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

        # optional normalization by the window's norm
        if self._window_norm:
            spec_f = spec_f / self.window.pow(2.0).sum().sqrt()
        # convert to magnitude or power (or return the complex values if power=None)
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
        # store the settings; they are saved with a preprocessor so it can be re-created
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.f_max = f_max if f_max is not None else float(sample_rate // 2)
        self.f_min = f_min
        self.n_stft = n_stft
        self.norm = norm
        self.mel_scale = mel_scale

        if f_min > self.f_max:
            raise ValueError(f"Require f_min: {f_min} <= f_max: {self.f_max}")

        # the triangular filter matrix (n_stft x n_mels), kept as a buffer so that it moves
        # with the module (e.g. to a GPU)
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
        """convert a linear-frequency spectrogram to mel bands

        Args:
            specgram: tensor with shape (..., freq, time)

        Returns:
            tensor with shape (..., n_mels, time)
        """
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
        # top_db is a distance below the maximum, so it must be positive
        if top_db is not None and top_db < 0:
            raise ValueError("top_db must be positive value")
        self.top_db = top_db
        # 10*log10 for power, 20*log10 for amplitude; amin avoids log(0)
        self.multiplier = 10.0 if stype == "power" else 20.0
        self.amin = 1e-10
        self.ref_value = 1.0
        self.db_multiplier = math.log10(max(self.amin, self.ref_value))

    def forward(self, x):
        """convert a power (or amplitude) spectrogram tensor to decibels

        Args:
            x: tensor with shape (..., freq, time) or (..., channels, freq, time)

        Returns:
            tensor of the same shape, in dB
        """
        # to decibels, relative to a reference of 1.0
        x_db = self.multiplier * torch.log10(torch.clamp(x, min=self.amin))
        x_db = x_db - self.multiplier * self.db_multiplier

        # optionally clip values more than top_db below each sample's maximum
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
    """describe a torch transform as a JSON-serializable dict

    Args:
        transform: a torchvision/torchaudio-style transform object (e.g. `TorchSpectrogram`)

    Returns:
        dict with keys module, class and params (the transform's constructor arguments),
        from which `deserialize_transform` re-creates it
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


from opensoundscape.preprocess import _io
from opensoundscape.preprocess.actions import ACTION_CLS_DICT

# register under the old module path (the decorators ran before `__module__` was changed)
for _key in [k for k in ACTION_CLS_DICT if k.startswith(__name__ + ".")]:
    del ACTION_CLS_DICT[_key]
for _obj in list(globals().values()):
    if isinstance(_obj, type) and _obj.__module__ == __name__:
        _obj.__module__ = "opensoundscape.preprocess.actions"
        if issubclass(_obj, BaseAction):
            ACTION_CLS_DICT[_io.build_name(_obj)] = _obj
