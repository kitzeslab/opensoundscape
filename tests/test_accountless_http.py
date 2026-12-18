"""SDK protocol and retry checks; no real W&B account or server is used."""

import json

import pytest

from accountless_support import FaultServer, sdk_api, send_event


@pytest.mark.parametrize(
    "fault", [None, 400, 401, 403, 429, 500, 502, 503, "reset", "truncated", "ack_lost"]
)
def test_sdk_fault_matrix(tmp_path, fault):
    from wandb.sdk.lib.service.service_connection import WandbApiFailedError

    with FaultServer(tmp_path) as server:
        api = sdk_api(server.url)
        if fault is not None:
            server.arm(fault)
        event = {
            "event_id": "event-001",
            "kind": "metrics",
            "metrics": {"loss": 0.2, "model_step": 9},
        }
        if fault in (400, 401, 403, "truncated"):
            with pytest.raises(WandbApiFailedError):
                send_event(api, event)
            # The SDK does not retry a successful HTTP response with a broken
            # body. The server already accepted it, so the outcome is uncertain.
            assert len(server.requests) == 1
            assert len(server.writes) == (1 if fault == "truncated" else 0)
        else:
            assert send_event(api, event) == {"accept": {"ok": True}}
            assert len(server.requests) == (1 if fault is None else 2)
            assert all(request["path"] == "/graphql" for request in server.requests)
            assert all(
                request["payload"]["variables"]["event"] == event
                for request in server.requests
            )
        assert send_event(api, {"event_id": "after", "kind": "recovery"}) == {
            "accept": {"ok": True}
        }


@pytest.mark.parametrize("deduplicate", [False, True])
def test_acknowledgement_loss_does_not_prove_server_idempotency(tmp_path, deduplicate):
    with FaultServer(tmp_path, deduplicate=deduplicate) as server:
        server.arm("ack_lost")
        event = {"event_id": "same-event", "kind": "metrics", "metrics": {"loss": 1}}
        send_event(sdk_api(server.url), event)
        assert len(server.requests) == 2
        assert len(server.writes) == (1 if deduplicate else 2)
        assert server.requests[0]["accepted"]


def test_consecutive_failures_exhaust_retries_then_same_client_recovers(tmp_path):
    from wandb.sdk.lib.service.service_connection import WandbApiFailedError

    with FaultServer(tmp_path) as server:
        api = sdk_api(server.url)
        server.arm(503, 503, 503)
        with pytest.raises(WandbApiFailedError):
            send_event(api, {"event_id": "failure"})
        assert len(server.requests) == 3 and not server.writes
        assert send_event(api, {"event_id": "recovered"}) == {"accept": {"ok": True}}


def test_timeout_after_acceptance_and_recovery(tmp_path):
    from wandb.sdk.lib.service.service_connection import WandbApiFailedError

    with FaultServer(tmp_path) as server:
        api = sdk_api(server.url)
        send_event(api, {"event_id": "warmup"})
        server.arm("timeout")
        with pytest.raises(WandbApiFailedError):
            send_event(api, {"event_id": "uncertain-ack"}, timeout=0.05)
        assert any(
            write["variables"]["event"]["event_id"] == "uncertain-ack"
            for write in server.writes
        )
        assert send_event(api, {"event_id": "after-timeout"}) == {
            "accept": {"ok": True}
        }


def test_recorder_does_not_keep_credentials(tmp_path):
    with FaultServer(tmp_path) as server:
        send_event(
            sdk_api(server.url),
            {
                "event_id": "redaction",
                "api_key": "fixture-sensitive-value",
                "nested": {"access_token": "fixture-sensitive-value"},
            },
        )
    assert "fixture-sensitive-value" not in (tmp_path / "requests.json").read_text()
    assert (
        "fixture-sensitive-value" not in (tmp_path / "accepted-writes.json").read_text()
    )
    assert (
        json.loads((tmp_path / "requests.json").read_text())[0]["payload"]["variables"][
            "event"
        ]["api_key"]
        == "[REDACTED]"
    )


@pytest.mark.parametrize(
    "fault",
    [None, 429, 500, 502, 503, "partial_upload", "reset", "ack_lost", "truncated"],
)
def test_real_table_media_upload_bytes_and_retries(tmp_path, fault):
    from pathlib import Path

    import wandb
    from wandb.proto import wandb_api_pb2

    from accountless_support import offline_snapshot, tiny_model, wave_data
    from opensoundscape.logging import WandBLogger, wandb_table
    from opensoundscape.ml.datasets import AudioFileDataset

    root, frame = wave_data(tmp_path)
    model = tiny_model()
    run = wandb.init(
        mode="offline", project="accountless", dir=str(tmp_path), reinit=True
    )
    directory = Path(run.dir).parent
    try:
        dataset = AudioFileDataset(
            frame, model.preprocessor, audio_root=root, bypass_augmentations=True
        )
        WandBLogger(run, watch_freq=None).log_metrics(
            {"actual_table": wandb_table(dataset, raise_exceptions=True)}
        )
    finally:
        run.finish()
    entries = offline_snapshot(directory)["artifacts"]
    selected = [
        next(entry for entry in entries if entry["path"].endswith(suffix))
        for suffix in (".wav", ".png", ".table.json")
    ]
    with FaultServer(tmp_path / "uploads") as server:
        api = sdk_api(server.url)
        for entry in selected:
            source = Path(entry["local_path"])
            content = source.read_bytes()
            begin = len(server.requests)
            if fault is not None:
                server.arm(fault)
            request = wandb_api_pb2.ApiRequest()
            request.upload_file_request.path = str(source)
            request.upload_file_request.url = server.url + "/media/" + source.name
            request.upload_file_request.headers["Content-Type"] = (
                "application/octet-stream"
            )
            api.send_api_request(request, timeout=6)
            attempts = server.requests[begin:]
            assert len(attempts) == (1 if fault in (None, "truncated") else 2)
            assert (
                attempts[-1]["received_size"]
                == attempts[-1]["declared_size"]
                == len(content)
            )
            assert (
                server.directory / f"upload-{attempts[-1]['sequence']}.bin"
            ).read_bytes() == content
            assert source.read_bytes() == content
            if fault == "partial_upload":
                assert (
                    attempts[0]["received_size"] < len(content)
                    and not attempts[0]["accepted"]
                )
            if fault == "ack_lost":
                assert sum(attempt["accepted"] for attempt in attempts) == 2
