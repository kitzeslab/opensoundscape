"""Local verification utilities; this is a protocol fixture, not a W&B server."""

import hashlib
import json
import socket
import struct
import threading
import time
import zlib
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from wandb.proto import wandb_internal_pb2


def sanitized(value):
    """Drop credential fields; never collect authorization/cookie headers."""
    if isinstance(value, dict):
        return {
            key: (
                "[REDACTED]"
                if any(
                    word in str(key).lower().replace("_", "").replace("-", "")
                    for word in (
                        "password",
                        "token",
                        "cookie",
                        "apikey",
                        "authorization",
                    )
                )
                else sanitized(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitized(item) for item in value]
    return value


class FaultServer:
    """Loopback GraphQL/media fixture with explicit acceptance and retry policy."""

    def __init__(self, evidence_dir, deduplicate=False):
        self.directory = Path(evidence_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.requests = []
        self.writes = []
        self.deduplicate = deduplicate
        self.faults = []
        self.seen = set()
        self.lock = threading.Lock()
        state = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def process(self):
                size = int(self.headers.get("Content-Length", 0))
                with state.lock:
                    fault = state.faults.pop(0) if state.faults else None
                body = self.rfile.read(size // 2 if fault == "partial_upload" else size)
                try:
                    payload = sanitized(json.loads(body))
                except (ValueError, UnicodeDecodeError):
                    payload = {"binary_sha256": hashlib.sha256(body).hexdigest()}
                record = {
                    "sequence": 0,
                    "method": self.command,
                    "path": self.path,
                    "headers": {
                        name: self.headers[name]
                        for name in ("Content-Type", "Content-Length", "User-Agent")
                        if name in self.headers
                    },
                    "declared_size": size,
                    "received_size": len(body),
                    "payload": payload,
                    "fault": fault,
                    "accepted": False,
                }
                with state.lock:
                    record["sequence"] = len(state.requests)
                    state.requests.append(record)
                    accepted = fault in (None, "ack_lost", "truncated", "timeout")
                    if accepted:
                        event_id = (
                            payload.get("variables", {})
                            .get("event", {})
                            .get("event_id")
                        )
                        if not (
                            state.deduplicate and event_id and event_id in state.seen
                        ):
                            state.writes.append(payload)
                            if event_id:
                                state.seen.add(event_id)
                        record["accepted"] = True
                    if self.command == "PUT":
                        # Only generated fixture media is written, never arbitrary request headers.
                        (
                            state.directory / f"upload-{record['sequence']}.bin"
                        ).write_bytes(body)
                if fault in ("reset", "ack_lost", "partial_upload"):
                    try:
                        self.connection.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    self.connection.close()
                    return
                if fault == "timeout":
                    time.sleep(0.4)
                status = fault if isinstance(fault, int) else 200
                response = json.dumps({"data": {"accept": {"ok": True}}}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.send_header("Retry-After", "0")
                self.end_headers()
                try:
                    self.wfile.write(response[:8] if fault == "truncated" else response)
                    self.wfile.flush()
                    if fault == "truncated":
                        self.connection.shutdown(socket.SHUT_RDWR)
                        self.connection.close()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

            do_POST = process
            do_PUT = process

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def arm(self, *faults):
        with self.lock:
            self.faults.extend(faults)

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        assert not self.thread.is_alive()
        self.dump()

    def dump(self):
        (self.directory / "requests.json").write_text(
            json.dumps(self.requests, indent=2), encoding="utf8"
        )
        (self.directory / "accepted-writes.json").write_text(
            json.dumps(self.writes, indent=2), encoding="utf8"
        )


def sdk_api(url, retries=2):
    import wandb
    from wandb.apis.public.service_api import ServiceApi

    # No API key, cookie, account or login. Requests go only to loopback.
    return ServiceApi(
        wandb.Settings(
            base_url=url,
            api_key=None,
            x_graphql_retry_max=retries,
            x_graphql_retry_wait_min_seconds=0.01,
            x_graphql_retry_wait_max_seconds=0.02,
            x_file_transfer_retry_max=retries,
            x_file_transfer_retry_wait_min_seconds=0.01,
            x_file_transfer_retry_wait_max_seconds=0.02,
        ),
        timeout=6,
    )


def send_event(api, event, timeout=None):
    return api.execute_graphql(
        "mutation Accept($event: JSON!) { accept(event: $event) { ok } }",
        {"event": event},
        timeout=timeout,
    )


def read_verified_records(run_dir):
    """Validate every actual W&B fragment CRC and reconstruct protobuf records."""
    raw = next(Path(run_dir).glob("*.wandb")).read_bytes()
    assert raw[:7] == b":W&B\xe1\xbe\x00"
    offset, pieces, records, fragment_count = 7, [], [], 0
    while offset < len(raw):
        remaining = 32768 - offset % 32768
        if remaining < 7:
            assert not any(raw[offset : offset + remaining])
            offset += remaining
            continue
        assert offset + 7 <= len(raw)
        checksum, size, kind = struct.unpack("<IHB", raw[offset : offset + 7])
        offset += 7
        assert kind in (1, 2, 3, 4)
        piece = raw[offset : offset + size]
        assert len(piece) == size and size <= remaining - 7
        assert checksum == zlib.crc32(piece, zlib.crc32(bytes([kind]))) & 0xFFFFFFFF
        offset += size
        fragment_count += 1
        if kind in (1, 2):
            assert not pieces
        pieces.append(piece)
        if kind in (1, 4):
            record = wandb_internal_pb2.Record()
            record.ParseFromString(b"".join(pieces))
            records.append(record)
            pieces = []
    assert not pieces and offset == len(raw)
    return records, fragment_count


def offline_snapshot(run_dir):
    records, fragments = read_verified_records(run_dir)
    history, config, artifacts = [], {}, []
    for record in records:
        kind = record.WhichOneof("record_type")
        if kind == "history":
            row = {}
            for item in record.history.item:
                keys = list(item.nested_key) or [item.key]
                target = row
                for key in keys[:-1]:
                    target = target.setdefault(key, {})
                target[keys[-1]] = json.loads(item.value_json)
            history.append(row)
        if kind == "config":
            for item in record.config.update:
                keys = list(item.nested_key) or [item.key]
                target = config
                for key in keys[:-1]:
                    target = target.setdefault(key, {})
                target[keys[-1]] = json.loads(item.value_json)
        if kind == "artifact":
            for entry in record.artifact.manifest.contents:
                artifacts.append(
                    {
                        "path": entry.path,
                        "local_path": entry.local_path,
                        "size": entry.size,
                        "digest": entry.digest,
                    }
                )
    result = {
        "history": history,
        "config": config,
        "artifacts": artifacts,
        "fragment_count": fragments,
        "record_kinds": dict(
            Counter(record.WhichOneof("record_type") for record in records)
        ),
    }
    (Path(run_dir) / "independently-decoded.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
    assert [row["_step"] for row in history] == list(range(len(history)))
    return result


def wave_data(directory):
    root = Path(directory) / "audio root" / "nested"
    root.mkdir(parents=True)
    t = np.arange(16000) / 16000
    for index in range(2):
        sf.write(
            root / f"sample{index}.wav",
            0.15 * np.sin(2 * np.pi * (310 + index * 120) * t),
            16000,
        )
    return root, pd.DataFrame(
        [[1, 0], [0, 1]], columns=[0, 1], index=["sample0.wav", "sample1.wav"]
    )


def tiny_model(cls=None):
    from opensoundscape import CNN

    cls = cls or CNN
    network = torch.nn.Sequential(
        torch.nn.Conv2d(3, 2, 1),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(2, 2),
    )
    return cls(
        network,
        classes=[0, 1],
        sample_duration=1,
        sample_rate=16000,
        height=32,
        width=32,
    )
