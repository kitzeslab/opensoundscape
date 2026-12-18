"""Real audio recovery with real Offline SDK and a test-only HTTP mirror.

The mirror is deliberately explicit: Offline itself performs no remote upload.
Its fixture protocol does not implement W&B's run/history/finish endpoints.
"""

import json
import os
from pathlib import Path

import pytest
import torch
import wandb
from wandb.proto import wandb_api_pb2
from wandb.sdk.lib.service.service_connection import WandbApiFailedError

from accountless_support import (
    FaultServer,
    offline_snapshot,
    sdk_api,
    send_event,
    tiny_model,
    wave_data,
)
from opensoundscape import logging
from opensoundscape.logging import WandBLogger, wandb_table
from opensoundscape.ml.datasets import AudioFileDataset
from opensoundscape.ml.lightning import LightningSpectrogramModule

CASES = [
    ("cnn", case)
    for case in (
        "metrics_reset",
        "metrics_timeout",
        "table_partial",
        "finish_reset",
        "cleanup_reset",
        "keyboard_cleanup",
        "timeout_cleanup",
        "connection_cleanup",
        "response_truncated",
    )
]
CASES += [
    ("lightning", case) for case in ("metrics_reset", "finish_reset", "cleanup_reset")
]


@pytest.mark.parametrize("engine,scenario", CASES)
def test_three_audio_operations_recover_in_one_process(
    tmp_path, monkeypatch, engine, scenario
):
    root, frame = wave_data(tmp_path)
    model = tiny_model(LightningSpectrogramModule if engine == "lightning" else None)
    pid = os.getpid()
    gradients = []
    original_hook = next(model.network.parameters()).register_hook(
        lambda grad: gradients.append(float(grad.norm()))
    )
    run = wandb.init(
        mode="offline", dir=str(tmp_path), project="accountless", reinit=True
    )
    run_dir = Path(run.dir).parent
    primary = {
        "keyboard_cleanup": KeyboardInterrupt("primary-interrupt"),
        "timeout_cleanup": TimeoutError("primary-timeout"),
        "connection_cleanup": ConnectionResetError("primary-reset"),
    }.get(scenario)
    operation_pids, summaries = [], []

    with FaultServer(tmp_path / "http") as server:
        api = sdk_api(server.url)

        class MirroredLogger(WandBLogger):
            operation = 0
            triggered = False
            setup_calls = 0
            finish_calls = 0

            def __init__(self):
                super().__init__(
                    run,
                    watch_freq=1,
                    log_interval=1,
                    gradcam=False,
                    n_preview_samples=1,
                    n_top_samples=1,
                )
                self.event_ids = []

            def setup(self, *args, **kwargs):
                self.setup_calls += 1
                super().setup(*args, **kwargs)

            def update_config(self, values):
                super().update_config(values)
                send_event(
                    api,
                    {
                        "kind": "config",
                        "operation": self.operation,
                        "keys": sorted(map(str, values)),
                    },
                )

            def log_metrics(self, metrics, step=None, **kwargs):
                event_id = f"op{self.operation}-event{len(self.event_ids)}"
                super().log_metrics(
                    dict(metrics, event_id=event_id), step=step, **kwargs
                )
                self.event_ids.append(event_id)
                loss_event = "loss" in metrics or "train_loss_step" in metrics
                event = {
                    "event_id": event_id,
                    "operation": self.operation,
                    "kind": (
                        "table"
                        if any(
                            isinstance(value, wandb.Table) for value in metrics.values()
                        )
                        else "metrics"
                    ),
                    "keys": list(map(str, metrics)),
                }
                if self.operation == 0 and loss_event and not self.triggered:
                    self.triggered = True
                    assert gradients, "The fault must follow a real backward pass"
                    if scenario == "metrics_reset":
                        server.arm("reset", "reset", "reset")
                    elif scenario == "metrics_timeout":
                        server.arm("timeout")
                        return send_event(api, event, timeout=0.05)
                    elif scenario == "response_truncated":
                        server.arm("truncated")
                    elif scenario == "table_partial":
                        dataset = AudioFileDataset(
                            frame,
                            model.preprocessor,
                            audio_root=root,
                            bypass_augmentations=True,
                        )
                        super().log_metrics(
                            {"fault_table": wandb_table(dataset, raise_exceptions=True)}
                        )
                        request = wandb_api_pb2.ApiRequest()
                        request.upload_file_request.path = str(root / "sample0.wav")
                        request.upload_file_request.url = (
                            server.url + "/media/actual-sample.wav"
                        )
                        request.upload_file_request.headers["Content-Type"] = (
                            "audio/wav"
                        )
                        server.arm("partial_upload", "partial_upload", "partial_upload")
                        return api.send_api_request(request, timeout=6)
                    elif primary is not None:
                        server.arm("reset", "reset", "reset")
                        with pytest.raises(WandbApiFailedError):
                            send_event(api, event)
                        raise primary
                send_event(api, event)

            def finish(self, *args, **kwargs):
                self.finish_calls += 1
                try:
                    if self.operation == 0 and scenario == "finish_reset":
                        server.arm("reset", "reset", "reset")
                    send_event(
                        api, {"kind": "operation_finish", "operation": self.operation}
                    )
                finally:
                    super().finish(*args, **kwargs)

        logger = MirroredLogger()
        model.model_logger = logger
        unwatch = run.unwatch

        def faulty_unwatch(network):
            unwatch(network)
            if logger.operation == 0 and (
                scenario.endswith("_cleanup") or scenario == "cleanup_reset"
            ):
                raise ConnectionResetError("secondary-cleanup-reset")

        monkeypatch.setattr(run, "unwatch", faulty_unwatch)
        try:
            for operation in range(3):
                logger.operation = operation
                operation_pids.append(os.getpid())
                previous = {
                    name: value.clone()
                    for name, value in model.network.state_dict().items()
                }
                grad_count = len(gradients)

                def train():
                    if engine == "cnn":
                        model.train(
                            frame,
                            frame,
                            steps=2,
                            batch_size=2,
                            audio_root=root,
                            save_path=tmp_path / f"models-{operation}",
                            validation_interval=1,
                            reload_best_at_end=False,
                            invalid_samples_log=None,
                            progress_bar=False,
                        )
                    else:
                        model.fit_with_trainer(
                            frame,
                            frame,
                            epochs=1,
                            batch_size=1,
                            audio_root=root,
                            save_path=tmp_path / f"models-{operation}",
                            logger=False,
                            accelerator="cpu",
                            enable_progress_bar=False,
                            enable_model_summary=False,
                            num_sanity_val_steps=0,
                            invalid_samples_log=None,
                        )

                if operation == 0:
                    expected = (
                        type(primary)
                        if primary is not None
                        else (
                            ConnectionResetError
                            if scenario == "cleanup_reset"
                            else WandbApiFailedError
                        )
                    )
                    with pytest.raises(expected) as caught:
                        train()
                    if primary is not None:
                        assert caught.value is primary
                        assert any(
                            "secondary-cleanup-reset" in note
                            for note in caught.value.__notes__
                        )
                else:
                    train()
                assert len(gradients) > grad_count
                assert any(
                    not torch.equal(previous[name], value)
                    for name, value in model.network.state_dict().items()
                )
                assert (
                    original_hook.id in next(model.network.parameters())._backward_hooks
                )
                assert (
                    not logger._watch_requested
                    and not logger._watch_metadata
                    and not logger._hook_mappings
                )
                assert not getattr(model, "_logger_operation_active", False)
                assert not logging._active_models and not logging._active_loggers
                assert not any(
                    getattr(module, "_wandb_watch_called", False)
                    for module in model.network.modules()
                )
                logger.log_metrics({"operation_completed": operation})
                summaries.append(
                    {
                        "operation": operation,
                        "gradients": len(gradients) - grad_count,
                        "interrupted": operation == 0,
                    }
                )
            assert logger.setup_calls == logger.finish_calls == 3
            assert operation_pids == [pid] * 3
        finally:
            # Real Offline finish is local, independently of the HTTP mirror.
            run.finish()
    snapshot = offline_snapshot(run_dir)
    ids = [row["event_id"] for row in snapshot["history"] if "event_id" in row]
    assert ids == logger.event_ids and len(ids) == len(set(ids))
    assert [
        row["operation_completed"]
        for row in snapshot["history"]
        if "operation_completed" in row
    ] == [0, 1, 2]
    assert snapshot["record_kinds"]["exit"] == 1
    (tmp_path / "recovery-summary.json").write_text(
        json.dumps(
            {
                "pid": pid,
                "operation_pids": operation_pids,
                "engine": engine,
                "scenario": scenario,
                "operations": summaries,
                "event_ids": ids,
                "setup_calls": logger.setup_calls,
                "finish_calls": logger.finish_calls,
            },
            indent=2,
        ),
        encoding="utf8",
    )


def test_remote_finish_ack_loss_keeps_real_offline_data(tmp_path):
    run = wandb.init(
        mode="offline", project="accountless", dir=str(tmp_path), reinit=True
    )
    directory = Path(run.dir).parent
    WandBLogger(run, watch_freq=None).log_metrics({"event_id": "saved-before-finish"})
    with FaultServer(tmp_path / "finish") as server:
        api = sdk_api(server.url)
        server.arm("ack_lost")
        try:
            send_event(api, {"kind": "finish", "event_id": "fixture-finish"})
        finally:
            run.finish()
        assert len(server.requests) == len(server.writes) == 2
    snapshot = offline_snapshot(directory)
    assert [row["event_id"] for row in snapshot["history"]] == ["saved-before-finish"]
    assert snapshot["record_kinds"]["exit"] == 1
