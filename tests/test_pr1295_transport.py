"""Real wandb-core HTTP requests against a loopback-only fault server."""

import json
import hashlib
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import wandb

pytest.importorskip(
    "wandb.apis.public.service_api",
    reason="These transport tests target the current wandb-core sidecar API",
)


@pytest.fixture
def local_server(tmp_path):
    state = {"fault": None, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def handle_request(self):
            index = len(state["requests"])
            fault = state["fault"] if index == 0 else None
            size = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(size // 2 if fault == "partial" else size)
            state["requests"].append(
                {
                    "method": self.command,
                    "path": self.path,
                    "size": size,
                    "body": body,
                    "headers": {
                        name: self.headers[name]
                        for name in ("Content-Type", "Content-Length", "User-Agent")
                        if name in self.headers
                    },
                }
            )
            if fault in ("reset", "partial"):
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
                return
            if fault == "timeout":
                time.sleep(0.4)
            status = fault if isinstance(fault, int) else 200
            payload = json.dumps({"data": {"pr1295": {"ok": True}}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        do_POST = handle_request
        do_PUT = handle_request

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        assert not thread.is_alive()
        records = []
        for index, request in enumerate(state["requests"]):
            body = request["body"]
            (tmp_path / f"request-{index}.bin").write_bytes(body)
            records.append(
                {
                    "method": request["method"],
                    "path": request["path"],
                    "declared_size": request["size"],
                    "received_size": len(body),
                    "sha256": hashlib.sha256(body).hexdigest(),
                }
            )
        (tmp_path / "requests.json").write_text(json.dumps(records, indent=2))


def service_api(url):
    from wandb.apis.public.service_api import ServiceApi

    return ServiceApi(
        wandb.Settings(
            base_url=url,
            api_key=None,
            x_graphql_retry_max=2,
            x_graphql_retry_wait_min_seconds=0.01,
            x_graphql_retry_wait_max_seconds=0.02,
            x_file_transfer_retry_max=2,
            x_file_transfer_retry_wait_min_seconds=0.01,
            x_file_transfer_retry_wait_max_seconds=0.02,
        ),
        timeout=8,
    )


@pytest.mark.parametrize("fault", [500, 503, "reset"])
def test_core_graphql_retries_and_serializes_payload(local_server, fault):
    url, state = local_server
    state["fault"] = fault
    api = service_api(url)
    result = api.execute_graphql(
        "query Probe($value: Int!) { pr1295(value: $value) { ok } }", {"value": 7}
    )
    assert result == {"pr1295": {"ok": True}}
    assert len(state["requests"]) == 2
    bodies = [json.loads(request["body"]) for request in state["requests"]]
    assert all(body["variables"] == {"value": 7} for body in bodies)
    assert bodies[0] == bodies[1]
    assert all(request["path"] == "/graphql" for request in state["requests"])


@pytest.mark.parametrize("status", [400, 401, 403])
def test_core_graphql_permanent_http_errors_do_not_retry(local_server, status):
    from wandb.sdk.lib.service.service_connection import WandbApiFailedError

    url, state = local_server
    state["fault"] = status
    with pytest.raises(WandbApiFailedError):
        service_api(url).execute_graphql("query { pr1295 { ok } }")
    assert len(state["requests"]) == 1


@pytest.mark.parametrize("fault", [500, "partial"])
def test_core_media_upload_retries_preserve_bytes(local_server, tmp_path, fault):
    from wandb.proto import wandb_api_pb2

    url, state = local_server
    state["fault"] = fault
    payload = bytes(range(256)) * 2048
    path = tmp_path / "sample.wav"
    path.write_bytes(payload)
    api = service_api(url)
    request = wandb_api_pb2.ApiRequest()
    request.upload_file_request.path = str(path)
    request.upload_file_request.url = url + "/media/sample.wav"
    request.upload_file_request.headers["Content-Type"] = "audio/wav"
    api.send_api_request(request, timeout=8)
    assert len(state["requests"]) == 2
    assert state["requests"][-1]["body"] == payload
    assert state["requests"][-1]["headers"]["Content-Type"] == "audio/wav"
    assert path.read_bytes() == payload


def test_core_timeout_cancels_request_and_allows_next_request(local_server):
    from wandb.sdk.lib.service.service_connection import WandbApiFailedError

    url, state = local_server
    state["fault"] = "timeout"
    api = service_api(url)
    with pytest.raises(WandbApiFailedError):
        api.execute_graphql("query { pr1295 { ok } }", timeout=0.05)
    assert api.execute_graphql("query { pr1295 { ok } }") == {"pr1295": {"ok": True}}
    assert len(state["requests"]) >= 2
