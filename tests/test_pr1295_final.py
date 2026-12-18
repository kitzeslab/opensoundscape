"""Final remediation regressions: state ownership, data and training effects."""

import random
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import numpy as np
import pandas as pd
import pytest
import torch
import wandb

from opensoundscape import logging
from opensoundscape.annotations import BoxedAnnotations
from opensoundscape.audio import Audio, AudioOutOfBoundsError, MultiChannelAudio
from opensoundscape.logging import FileLogger, WandBLogger, logger_lifecycle
from opensoundscape.vector_database import normalize_windows_to_tuples
from test_pr1295_offline import audio_data
from test_pr1295_regressions import make_model


def test_sample_logging_does_not_change_training_weights(tmp_path, audio_data):
    root, frame = audio_data
    run = wandb.init(mode="offline", dir=str(tmp_path), reinit=True)
    try:
        weights = []
        for logger in [
            None,
            WandBLogger(run, watch_freq=None, gradcam=False, n_preview_samples=1),
        ]:
            torch.manual_seed(147)
            np.random.seed(147)
            random.seed(147)
            model = make_model()
            model.verbose = 0
            model.logger = logger
            model.train(
                frame,
                steps=2,
                batch_size=2,
                audio_root=root,
                save_path=tmp_path / str(len(weights)),
                invalid_samples_log=None,
                progress_bar=False,
                reload_best_at_end=False,
            )
            weights.append(
                {
                    key: value.clone()
                    for key, value in model.network.state_dict().items()
                }
            )
        for key in weights[0]:
            torch.testing.assert_close(weights[0][key], weights[1][key], rtol=0, atol=0)
    finally:
        run.finish()


def test_shared_logger_overlap_does_not_unwatch_owner():
    entered, release = Event(), Event()
    calls = []

    class Run:
        def log(self, *args, **kwargs):
            pass

        def watch(self, network, **kwargs):
            network.register_forward_hook(lambda *args: None)
            calls.append("watch")

        def unwatch(self, network):
            calls.append("unwatch")

    logger = WandBLogger(Run())

    class Model:
        def __init__(self):
            self.model_logger = logger
            self.network = torch.nn.Linear(1, 1)

        @logger_lifecycle("train")
        def operate(self, wait=False):
            if wait:
                entered.set()
                assert release.wait(5)

    owner, other = Model(), Model()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(owner.operate, True)
        assert entered.wait(5)
        try:
            with pytest.raises(RuntimeError, match="separate loggers"):
                other.operate()
            with pytest.raises(RuntimeError, match="same model"):
                owner.operate()
            assert calls == ["watch"]
            assert owner.network._forward_hooks
            assert not getattr(other, "_logger_operation_active", False)
        finally:
            release.set()
            future.result(timeout=5)
    assert calls == ["watch", "unwatch"]
    assert not owner.network._forward_hooks
    other.operate()
    assert not logging._active_models and not logging._active_loggers


def test_independent_logger_operations_can_overlap(tmp_path):
    barrier = Barrier(2)

    class Model:
        def __init__(self, name):
            self.model_logger = FileLogger(tmp_path / name)

        @logger_lifecycle("train")
        def operate(self):
            barrier.wait(timeout=5)
            self.model_logger.log_metrics({"value": 1})

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(Model(str(i)).operate) for i in range(2)]
        for future in futures:
            future.result(timeout=8)
    assert not logging._active_models and not logging._active_loggers


def test_python310_cleanup_context_has_no_cycle():
    class Primary(ValueError):
        add_note = None

    primary, cleanup = Primary("primary"), TimeoutError("cleanup")
    cleanup.__context__ = primary
    logging._add_cleanup_note(primary, cleanup)
    assert primary.__context__ is cleanup
    assert cleanup.__context__ is not primary


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
def test_annotation_missing_labels_subset_and_input_unchanged(missing):
    frame = pd.DataFrame(
        {"annotation": ["bird", missing], "start_time": [0, 1], "end_time": [1, 2]}
    )
    original = frame.copy(deep=True)
    annotations = BoxedAnnotations(frame)
    assert len(annotations.subset(["bird", None]).df) == 2
    assert len(annotations.subset([np.nan]).df) == 1
    converted = annotations.convert_labels({"bird": "owl"})
    assert converted.df.annotation.iloc[0] == "owl"
    assert pd.isna(converted.df.annotation.iloc[1])
    pd.testing.assert_frame_equal(frame, original)


def test_multichannel_out_of_bounds_is_backend_independent(tmp_path):
    import soundfile as sf

    path = tmp_path / "stereo.wav"
    sf.write(path, np.zeros((1600, 2)), 16000)
    with pytest.raises(AudioOutOfBoundsError):
        MultiChannelAudio.from_file(path, offset=5, out_of_bounds_mode="raise")
    empty = MultiChannelAudio.from_file(path, offset=5, out_of_bounds_mode="ignore")
    assert empty.samples.shape == (2, 0)
    assert (
        Audio.from_file(path, offset=5, out_of_bounds_mode="ignore").samples.size == 0
    )


def test_window_normalization_honors_precision():
    from types import SimpleNamespace

    window = SimpleNamespace(filename="root//bird.wav", offsets=[0.1234567, 0.9876543])
    assert normalize_windows_to_tuples([window], rounding_precision=2) == [
        ("root/bird.wav", 0.12, 0.99)
    ]


def test_finished_offline_run_is_not_silently_reused(tmp_path):
    run = wandb.init(mode="offline", dir=str(tmp_path), reinit=True)
    logger = WandBLogger(run, watch_freq=None)
    logger.log_metrics({"before": 1})
    run.finish()
    with pytest.raises(RuntimeError, match="finished"):
        logger.log_metrics({"discarded": 1})
    model = make_model()
    model.logger = logger
    with pytest.raises(RuntimeError, match="finished"):
        model([], False)
    assert not getattr(model, "_logger_operation_active", False)
    assert not logging._active_models and not logging._active_loggers


@pytest.mark.multiprocess
def test_real_audio_prediction_with_spawn_workers(audio_data):
    root, frame = audio_data
    model = make_model()
    serial = model.predict(
        frame, audio_root=root, batch_size=2, num_workers=0, progress_bar=False
    )
    parallel = model.predict(
        frame, audio_root=root, batch_size=2, num_workers=2, progress_bar=False
    )
    np.testing.assert_array_equal(serial.to_numpy(), parallel.to_numpy())


def test_saved_model_can_register_different_backward_hook_kind(tmp_path):
    model = make_model()
    original = model.network.register_full_backward_hook(lambda *args: None)
    path = tmp_path / "hooks.pt"
    model.save(path, pickle=True)
    loaded = torch.load(path, weights_only=False)
    handle = loaded.network.register_backward_hook(lambda *args: None)
    assert handle.id in loaded.network._backward_hooks
    assert original.id in model.network._backward_hooks
    assert model.network._is_full_backward_hook is True


def test_real_offline_watch_graph_can_repeat_without_stale_flags(tmp_path):
    run = wandb.init(mode="offline", dir=str(tmp_path), reinit=True)
    model = make_model()
    logger = WandBLogger(run, watch_freq=1, log_graph=True)
    try:
        for _ in range(2):
            logger.setup(model, stage="train")
            model.network(torch.randn(2, 3, 32, 32)).sum().backward()
            logger.finish(model, stage="train")
            assert all(
                not hasattr(module, "_wandb_watch_called")
                for module in model.network.modules()
            )
            assert not logger._watch_requested
    finally:
        logger.finish(model, stage="train")
        run.finish()


def test_existing_external_watch_is_not_removed_by_failed_lifecycle(tmp_path):
    run = wandb.init(mode="offline", dir=str(tmp_path), reinit=True)
    model = make_model()
    run.watch(model.network, log="all", log_freq=1)
    hooks = {
        id(module): set(module._forward_hooks) for module in model.network.modules()
    }
    model.logger = WandBLogger(run)
    try:
        with pytest.raises(RuntimeError, match="external W&B watch"):
            model.train(None)
        assert hooks == {
            id(module): set(module._forward_hooks) for module in model.network.modules()
        }
        assert not getattr(model, "_logger_operation_active", False)
    finally:
        run.unwatch(model.network)
        run.finish()


def test_silent_wav_augmentation_stays_finite():
    from opensoundscape.preprocess.action_functions import adaptive_random_gain

    audio = Audio.silence(duration=1, sample_rate=16000)
    result = adaptive_random_gain(audio)
    assert np.isfinite(result.samples).all()
    np.testing.assert_array_equal(result.samples, audio.samples)
    assert result is not audio


@pytest.mark.parametrize("rows", [0, 2])
def test_no_valid_predictions_preserves_eval_metric_dictionary(rows):
    model = make_model()
    with pytest.warns(UserWarning, match="no valid predictions"):
        result = model.eval(np.zeros((rows, 2)), np.full((rows, 2), np.nan))
    assert isinstance(result, dict)
    assert model.score_metric in result
    assert np.isnan(result[model.score_metric])
    for key in model.torch_metrics:
        assert np.isnan(result[key])
