"""Loading audio clips as fixed-length waveform arrays for frozen backbones"""

import warnings

import numpy as np

from opensoundscape.audio import Audio


class AudioFrontend:
    """Turns clips of audio files (or Audio objects) into fixed-length waveforms

    Loads the clip, resamples it to `sample_rate`, extends short clips with silence to
    `sample_duration`, trims long ones, and optionally normalizes and applies custom steps.

    Args:
        sample_rate: sample rate (Hz) that the model expects; the audio is resampled to it.
            None keeps the original sample rate.
        sample_duration: length of audio clips in seconds that the model expects
        resample_type: resampling method, see `Audio.resample`
            [default: "soxr_hq"]
        extend_short_clips: if True, clips shorter than sample_duration are extended with
            silence; if False they raise a ValueError
        peak_level: if not None, each clip is normalized so its peak absolute value is this
            (see `Audio.normalize`), e.g. 0.25 for Perch
        steps: optional list of functions `f(Audio) -> Audio` applied after loading and trimming,
            e.g. `[lambda a: a.bandpass(500, 10000)]`. Functions must be picklable if used with
            multiprocessing.
    """

    def __init__(
        self,
        sample_rate,
        sample_duration,
        resample_type="soxr_hq",
        extend_short_clips=True,
        peak_level=None,
        steps=(),
    ):
        self.sample_rate = sample_rate
        self.sample_duration = sample_duration
        self.resample_type = resample_type
        self.extend_short_clips = extend_short_clips
        self.peak_level = peak_level
        self.steps = list(steps)

    def to_dict(self):
        """configuration as a dictionary (custom `steps` are not included)"""
        if self.steps:
            warnings.warn("custom frontend `steps` are not saved with the model")
        return dict(
            sample_rate=self.sample_rate,
            sample_duration=self.sample_duration,
            resample_type=self.resample_type,
            extend_short_clips=self.extend_short_clips,
            peak_level=self.peak_level,
        )

    def load(self, path, start_time=0, duration=None):
        """load one clip from a file: returns a 1d float32 array"""
        duration = self.sample_duration if duration is None else duration
        audio = Audio.from_file(
            path,
            sample_rate=self.sample_rate,
            resample_type=self.resample_type,
            offset=start_time,
            duration=duration,
            load_metadata=False,
            out_of_bounds_mode="ignore",
        )
        return self.process(audio)

    def process(self, audio):
        """convert an Audio object to a 1d float32 array of the expected length"""
        if self.sample_rate is not None and audio.sample_rate != self.sample_rate:
            audio = audio.resample(self.sample_rate, resample_type=self.resample_type)
        if len(audio.samples) == 0:
            raise ValueError("received zero-length audio")
        if self.sample_duration is not None:
            if self.extend_short_clips:
                audio = audio.extend_to(self.sample_duration)
            elif audio.duration + 1e-6 < self.sample_duration:
                raise ValueError(
                    f"audio is {audio.duration} sec but the model requires "
                    f"{self.sample_duration} sec (extend_short_clips=False)"
                )
            audio = audio.trim(0, self.sample_duration)
        for step in self.steps:
            audio = step(audio)
        if self.peak_level is not None:
            audio = audio.normalize(peak_level=self.peak_level)
        return np.asarray(audio.samples, dtype=np.float32)
