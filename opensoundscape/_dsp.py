"""Private numerical routines for the lightweight core of OpenSoundscape

These functions replace what used to be done with torch, torchaudio and librosa, so that
audio loading, resampling, spectrograms, and annotation handling work with only
numpy, scipy, soundfile and soxr installed. They are private (no API guarantees);
use `Audio`, `Spectrogram`, and `MelSpectrogram` instead.

Numerical behavior matches the previous implementations:
 - STFT power spectrogram: torchaudio.transforms.Spectrogram(power=2, center=False)
 - mel filterbank: torchaudio.functional.melscale_fbanks
 - mel_frequencies and pcen: librosa
 - resample, load: librosa.resample, librosa.load (both use soxr and soundfile)
 - resize_bilinear: torch.nn.functional.interpolate(mode="bilinear", align_corners=False)

(tests/test_dsp.py checks parity against those packages when they are installed)

Functions that could use a lot of memory on long inputs (the STFT) process the input in chunks.
"""

import os

import numpy as np
import scipy.fft
import scipy.signal
import soundfile
import soxr
from numpy.lib.stride_tricks import sliding_window_view

# approximate max number of elements in the (frames x fft_size) array held in memory at once
# while computing an STFT (~64 MB as float32)
_STFT_CHUNK_ELEMENTS = 2**24
# only use multi-threaded FFTs when the input is large enough to benefit; this avoids
# oversubscribing cores when many small spectrograms are computed in worker processes
_STFT_THREADING_MIN_ELEMENTS = 2**22


def _float_dtype(x):
    """choose the floating point type to compute in

    Args:
        x: array-like of samples

    Returns:
        numpy dtype: the input's dtype if it is float32 or float64, otherwise float32
    """
    x = np.asarray(x)
    return x.dtype if x.dtype in (np.float32, np.float64) else np.dtype(np.float32)


# ---------------------------------------------------------------------------------------
# spectrograms
# ---------------------------------------------------------------------------------------
def get_window(window_samples, window="hann"):
    """create a window array of length window_samples

    Args:
        window_samples: length of window
        window: one of:
            - None or "hann": periodic Hann window (the default of torch/torchaudio)
            - any window name or (name, param) tuple accepted by scipy.signal.get_window,
              created as a periodic ("DFT-even") window
            - a callable taking window_samples and returning an array-like (e.g. np.ones,
              torch.ones, or torch.hann_window)
            - an array of length window_samples

    Returns:
        1d float64 numpy array of length window_samples
    """
    # default to the Hann window
    if window is None:
        window = "hann"
    # build the window from a function, a scipy window name/tuple, or an explicit array
    if callable(window):
        w = np.asarray(window(window_samples), dtype=np.float64)
    elif isinstance(window, (str, tuple)):
        w = scipy.signal.get_window(window, window_samples, fftbins=True)
    else:
        w = np.asarray(window, dtype=np.float64)
    # raise an error if the window does not have the requested length
    if w.shape != (window_samples,):
        raise ValueError(
            f"window must have shape ({window_samples},), got shape {w.shape}"
        )
    return w


def power_spectrogram(
    samples,
    window_samples,
    hop_samples,
    fft_size=None,
    window="hann",
    scale=1.0,
    transform=None,
):
    """STFT power spectrogram, abs(stft)**2 * scale, with no padding (center=False)

    Frames are `fft_size` samples long and start every `hop_samples` samples. If
    fft_size > window_samples, the window is zero-padded symmetrically to fft_size
    (matching torch.stft). The signal is processed in chunks of frames to limit memory use.

    Args:
        samples: 1d array of audio samples. float32 or float64 are preserved in the output,
            other dtypes are converted to float32.
        window_samples: window length in samples
        hop_samples: samples between the start of consecutive windows
        fft_size: number of fft points; if None, uses window_samples
        window: see get_window()
        scale: multiplies the power spectrogram (use 1/window_samples to normalize by window)
        transform: optional function applied to each chunk of the (scaled) power spectrogram,
            with shape (fft_size // 2 + 1, n_chunk_frames), returning an array with shape
            (n_out, n_chunk_frames). This lets reduced representations (e.g. mel bands) be
            built without holding the full spectrogram in memory.

    Returns:
        2d array with shape (fft_size // 2 + 1, n_windows), or (n_out, n_windows) if
        `transform` is provided
    """
    # compute in float32 or float64, matching the input where possible
    samples = np.asarray(samples)
    dtype = _float_dtype(samples)
    samples = samples.astype(dtype, copy=False)
    fft_size = window_samples if fft_size is None else fft_size
    # raise errors for settings that cannot produce a spectrogram
    if fft_size < window_samples:
        raise ValueError(
            f"fft_size ({fft_size}) must be >= window_samples ({window_samples})"
        )
    if hop_samples < 1:
        raise ValueError(f"hop_samples must be >= 1, got {hop_samples}")
    if len(samples) < fft_size:
        raise ValueError(
            f"Cannot compute a spectrogram of {len(samples)} samples with "
            f"fft_size={fft_size}: the signal is shorter than one window."
        )

    # build the window, zero-padded on both sides if the fft is longer than the window
    w = get_window(window_samples, window)
    if fft_size > window_samples:
        pad_left = (fft_size - window_samples) // 2
        w = np.pad(w, (pad_left, fft_size - window_samples - pad_left))
    w = w.astype(dtype)

    # number of complete windows, how many to process at a time (to bound memory use),
    # and whether the FFT is large enough to be worth running multi-threaded
    n_frames = (len(samples) - fft_size) // hop_samples + 1
    out = None
    chunk = max(1, _STFT_CHUNK_ELEMENTS // fft_size)
    workers = -1 if n_frames * fft_size >= _STFT_THREADING_MIN_ELEMENTS else None

    # compute the spectrogram one chunk of windows at a time
    for start in range(0, n_frames, chunk):
        stop = min(n_frames, start + chunk)
        # view of the samples covering this chunk, as overlapping windows (no copy)
        segment = samples[start * hop_samples : (stop - 1) * hop_samples + fft_size]
        frames = sliding_window_view(segment, fft_size)[::hop_samples]
        # window each frame, FFT it, and convert to power (frequency x time)
        X = scipy.fft.rfft(frames * w, axis=-1, workers=workers)
        power = ((X.real**2 + X.imag**2) * scale).T
        # optionally reduce the chunk (e.g. to mel bands) before storing it
        if transform is not None:
            power = transform(power)
        # allocate the output once the number of output rows is known
        if out is None:
            out = np.empty((power.shape[0], n_frames), dtype=power.dtype)
        out[:, start:stop] = power
    return out


def _hz_to_mel(freq, mel_scale):
    """convert frequencies in Hz to mels

    Args:
        freq: frequency or array of frequencies (Hz)
        mel_scale: "htk" or "slaney"

    Returns:
        float64 array of the same shape, in mels
    """
    freq = np.asarray(freq, dtype=np.float64)
    # HTK mel scale: a single logarithmic formula
    if mel_scale == "htk":
        return 2595.0 * np.log10(1.0 + freq / 700.0)
    # Slaney mel scale: linear below 1000 Hz, logarithmic above
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        freq >= min_log_hz,
        min_log_mel + np.log(np.maximum(freq, 1e-9) / min_log_hz) / logstep,
        freq / f_sp,
    )


def _mel_to_hz(mels, mel_scale):
    """convert mels to frequencies in Hz (inverse of `_hz_to_mel`)

    Args:
        mels: value or array of values in mels
        mel_scale: "htk" or "slaney"

    Returns:
        float64 array of the same shape, in Hz
    """
    mels = np.asarray(mels, dtype=np.float64)
    # HTK mel scale inverse
    if mel_scale == "htk":
        return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    # Slaney mel scale inverse: linear below 1000 Hz, logarithmic above
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        mels >= min_log_mel,
        min_log_hz * np.exp(logstep * (mels - min_log_mel)),
        f_sp * mels,
    )


def _check_mel_scale(mel_scale):
    """raise a ValueError unless mel_scale is "htk" or "slaney" """
    if mel_scale not in ("htk", "slaney"):
        raise ValueError(f"mel_scale must be 'htk' or 'slaney', got {mel_scale!r}")


def mel_frequencies(n_mels, f_min, f_max, mel_scale="htk"):
    """frequencies (Hz) equally spaced on the mel scale; equivalent to librosa.mel_frequencies

    Args:
        n_mels: number of frequencies to return
        f_min, f_max: lowest and highest frequency (Hz)
        mel_scale: "htk" or "slaney"

    Returns:
        1d float64 array of length n_mels, in Hz
    """
    _check_mel_scale(mel_scale)
    mels = np.linspace(
        _hz_to_mel(f_min, mel_scale), _hz_to_mel(f_max, mel_scale), n_mels
    )
    return _mel_to_hz(mels, mel_scale)


def mel_filterbank(
    n_freqs, f_min, f_max, n_mels, sample_rate, mel_scale="htk", norm=None
):
    """triangular mel filterbank, equivalent to torchaudio.functional.melscale_fbanks

    Args:
        n_freqs: number of linearly spaced fft bins from 0 to sample_rate // 2
        f_min, f_max: frequency range (Hz) of the filterbank
        n_mels: number of mel bands
        sample_rate: sample rate of the audio (Hz)
        mel_scale: "htk" or "slaney"
        norm: None or "slaney" (divide each band by its width in Hz)

    Returns:
        array with shape (n_freqs, n_mels); apply with `fb.T @ power_spectrogram`
    """
    _check_mel_scale(mel_scale)
    if norm not in (None, "slaney"):
        raise ValueError(f"norm must be None or 'slaney', got {norm!r}")
    # frequency (Hz) of each fft bin
    all_freqs = np.linspace(0, sample_rate // 2, n_freqs)
    # band edges: n_mels + 2 points equally spaced on the mel scale (each triangle spans 3)
    f_pts = _mel_to_hz(
        np.linspace(
            _hz_to_mel(f_min, mel_scale), _hz_to_mel(f_max, mel_scale), n_mels + 2
        ),
        mel_scale,
    )
    # each triangle rises linearly from its left edge to its center ("up") and falls to its
    # right edge ("down"); the filter is the lower of the two lines, clipped at zero
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    # optionally divide each band by its width so that bands have equal area
    if norm == "slaney":
        fb *= (2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels]))[None, :]
    return fb


# arguments of librosa.pcen that `pcen` implements natively
_PCEN_NATIVE_KWARGS = {"gain", "bias", "power", "time_constant", "eps", "b"}


def pcen(S, sr, hop_length, **kwargs):
    """per-channel energy normalization of a power spectrogram (frequency x time)

    Equivalent to librosa.pcen(S=S, sr=sr, hop_length=hop_length, **kwargs). The common
    arguments (gain, bias, power, time_constant, eps, b) are implemented here; if any other
    librosa.pcen argument is passed (e.g. max_size, ref, zi) this function calls librosa,
    which must then be installed.

    Args:
        S: power spectrogram with shape (frequency, time)
        sr: sample rate of the audio (Hz)
        hop_length: samples between spectrogram frames
        **kwargs: arguments of librosa.pcen

    Returns:
        array with the same shape as S
    """
    # hand off to librosa for arguments that are not implemented here
    if not set(kwargs) <= _PCEN_NATIVE_KWARGS:
        try:
            import librosa
        except ImportError as exc:
            raise ImportError(
                f"pcen arguments {sorted(set(kwargs) - _PCEN_NATIVE_KWARGS)} require "
                "librosa; install it with `pip install librosa`."
            ) from exc
        return librosa.pcen(S=S, sr=sr, hop_length=hop_length, **kwargs)

    # read the settings, using librosa's defaults
    gain = kwargs.get("gain", 0.98)
    bias = kwargs.get("bias", 2)
    power = kwargs.get("power", 0.5)
    time_constant = kwargs.get("time_constant", 0.4)
    eps = kwargs.get("eps", 1e-6)
    b = kwargs.get("b", None)
    # raise an error for values outside the allowed ranges
    for name, value, strict in (
        ("power", power, False),
        ("gain", gain, False),
        ("bias", bias, False),
        ("eps", eps, True),
        ("time_constant", time_constant, True),
    ):
        if value < 0 or (strict and value == 0):
            raise ValueError(
                f"{name}={value} must be {'positive' if strict else 'non-negative'}"
            )
    # smoothing coefficient of the first-order filter, from the time constant unless given
    if b is None:
        t_frames = time_constant * sr / float(hop_length)
        b = (np.sqrt(1 + 4 * t_frames**2) - 1) / (2 * t_frames**2)
    if not 0 <= b <= 1:
        raise ValueError(f"b={b} must be between 0 and 1")

    # use magnitudes if given a complex spectrogram
    S = np.asarray(S)
    if np.iscomplexobj(S):
        S = np.abs(S)
    # (librosa does not scale the initial filter state by the first frame)
    zi = scipy.signal.lfilter_zi([b], [1, b - 1]).reshape([1] * S.ndim)
    # smooth each frequency band over time (the "automatic gain control" of PCEN)
    S_smooth, _ = scipy.signal.lfilter([b], [1, b - 1], S, zi=zi, axis=-1)
    # divide by the smoothed energy (as a negative power), then compress with a root
    smooth = np.exp(-gain * (np.log(eps) + np.log1p(S_smooth / eps)))
    if power == 0:
        return np.log1p(S * smooth)
    if bias == 0:
        return np.exp(power * (np.log(S) + np.log(smooth)))
    return (bias**power) * np.expm1(power * np.log1p(S * smooth / bias))


def resize_bilinear(image, height, width):
    """bilinear resize of an array with shape (channels, h, w) to (channels, height, width)

    Same result as torch.nn.functional.interpolate(mode="bilinear", align_corners=False)
    (no antialiasing, so downsampling by large factors aliases).
    Returns a float32 array.
    """
    # (image has shape (channels, h, w))
    image = np.asarray(image, dtype=np.float32)
    _, h, w = image.shape

    def _indices(n_in, n_out):
        """for each output position: the two neighboring input positions and the weight of the
        second one (pixel centers are aligned, as in align_corners=False)"""
        src = np.clip((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0, None)
        lo = np.minimum(np.floor(src).astype(np.intp), n_in - 1)
        hi = np.minimum(lo + 1, n_in - 1)
        return lo, hi, (src - lo).astype(np.float32)

    # neighbors and weights along the vertical and horizontal axes
    y0, y1, wy = _indices(h, height)
    x0, x1, wx = _indices(w, width)
    # interpolate vertically first, then horizontally
    rows = (
        image[:, y0, :] * (1 - wy)[None, :, None] + image[:, y1, :] * wy[None, :, None]
    )
    return rows[:, :, x0] * (1 - wx) + rows[:, :, x1] * wx


# ---------------------------------------------------------------------------------------
# audio I/O and resampling
# ---------------------------------------------------------------------------------------
_SOXR_QUALITY = {
    "soxr_qq": "QQ",
    "soxr_lq": "LQ",
    "soxr_mq": "MQ",
    "soxr_hq": "HQ",
    "soxr_vhq": "VHQ",
}


def resample(samples, orig_sr, target_sr, res_type="soxr_hq"):
    """resample audio along the last axis; equivalent to librosa.resample

    Args:
        samples: array with shape (n,) or (channels, n)
        orig_sr, target_sr: original and desired sample rates
        res_type: "soxr_qq", "soxr_lq", "soxr_mq", "soxr_hq", or "soxr_vhq" are handled with
            soxr. Any other value (e.g. "kaiser_best", "polyphase") is passed to
            librosa.resample, which must then be installed.

    The output has ceil(n * target_sr / orig_sr) samples (as in librosa).

    Returns:
        resampled array with the same number of dimensions as `samples`
    """
    # nothing to do if the sample rates already match
    if orig_sr == target_sr:
        return samples
    # resampling methods that soxr does not provide are done by librosa
    if res_type not in _SOXR_QUALITY:
        try:
            import librosa
        except ImportError as exc:
            raise ImportError(
                f"resample_type={res_type!r} requires librosa (`pip install librosa`); "
                f"without it, use one of {sorted(_SOXR_QUALITY)}."
            ) from exc
        return librosa.resample(
            samples, orig_sr=orig_sr, target_sr=target_sr, res_type=res_type
        )

    # soxr works on float32/float64 arrays
    samples = np.asarray(samples)
    if samples.dtype not in (np.float32, np.float64):
        samples = samples.astype(np.float32)
    quality = _SOXR_QUALITY[res_type]
    if samples.ndim == 1:
        out = soxr.resample(samples, orig_sr, target_sr, quality=quality)
    else:  # soxr expects (n_samples, channels)
        out = soxr.resample(samples.T, orig_sr, target_sr, quality=quality).T
    # soxr rounds the output length down; match librosa's convention (round up) by trimming
    # or zero-padding the end to the expected length
    n_out = int(np.ceil(samples.shape[-1] * float(target_sr) / orig_sr))
    if out.shape[-1] >= n_out:
        return np.ascontiguousarray(out[..., :n_out])
    pad = [(0, 0)] * (out.ndim - 1) + [(0, n_out - out.shape[-1])]
    return np.pad(out, pad)


def to_mono(samples):
    """mix multi-channel audio down to one channel

    Args:
        samples: array with shape (channels, n), or a 1d array of samples

    Returns:
        1d array: the mean over channels (a 1d input is returned unchanged)
    """
    samples = np.asarray(samples)
    return samples if samples.ndim <= 1 else np.mean(samples, axis=0)


def load_samples(
    path, sample_rate=None, res_type="soxr_hq", mono=True, offset=0, duration=None
):
    """load audio with soundfile and optionally resample; equivalent to librosa.load

    Files that soundfile (libsndfile) cannot decode are loaded with librosa if it is
    installed (which falls back to audioread, e.g. using ffmpeg), otherwise the error is raised.

    Args:
        path: path to audio file
        sample_rate: if not None, resample to this rate
        res_type: see resample()
        mono: if True, average channels; if False, returns shape (channels, n) for
            multi-channel audio
        offset: start reading this many seconds into the file
        duration: read at most this many seconds (None: read to the end)

    Returns:
        (samples, sample_rate), where samples is a float64 array (convert with .astype if
        desired). Samples are float64 because soundfile cannot read float32 from some
        formats (https://github.com/bastibe/python-soundfile/issues/349).
    """
    # raise a clear error for missing files (instead of falling back to librosa)
    if isinstance(path, (str, os.PathLike)) and not os.path.exists(path):
        raise FileNotFoundError(f"No such audio file: {path}")
    try:
        with soundfile.SoundFile(path) as sf_desc:
            # convert the requested offset and duration from seconds to samples
            sr_native = sf_desc.samplerate
            start = int(offset * sr_native) if offset else 0
            n_frames = int(duration * sr_native) if duration is not None else -1
            if start < 0:
                # the requested period begins before the start of the file: read only the
                # part of it that exists
                if n_frames >= 0:
                    n_frames = max(0, n_frames + start)
                start = 0
            # an offset beyond the end of the file results in 0 samples
            sf_desc.seek(min(start, sf_desc.frames))
            samples = sf_desc.read(frames=n_frames, dtype="float64", always_2d=False).T
    except soundfile.LibsndfileError as exc:
        # soundfile could not decode the file: try librosa (which can use ffmpeg), or
        # re-raise soundfile's error if librosa is not installed
        try:
            import librosa
        except ImportError:
            raise exc
        return librosa.load(
            path,
            sr=sample_rate,
            res_type=res_type,
            mono=mono,
            offset=offset,
            duration=duration,
            dtype=None,
        )

    # mix down to one channel and resample, if requested
    if mono:
        samples = to_mono(samples)
    if sample_rate is not None:
        samples = resample(samples, sr_native, sample_rate, res_type=res_type)
    else:
        sample_rate = sr_native
    return samples, sample_rate


def get_duration(path):
    """duration (seconds) of an audio file, equivalent to librosa.get_duration(path=path)

    Uses soundfile; for files it cannot read, uses librosa (if installed).

    Args:
        path: path to an audio file

    Returns:
        duration in seconds (float)
    """
    # raise a clear error for missing files
    if isinstance(path, (str, os.PathLike)) and not os.path.exists(path):
        raise FileNotFoundError(f"No such audio file: {path}")
    try:
        return soundfile.info(str(path)).duration
    except soundfile.LibsndfileError as exc:
        # soundfile cannot read this format: ask librosa, or re-raise if it is not installed
        try:
            import librosa
        except ImportError:
            raise exc
        return librosa.get_duration(path=path)
