"""Gateway route tests for /v1/files and /v1/batches."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient

from orchestrator.gateway.app import create_app


# Real transactions: the gateway writes from its own thread, and an open test
# transaction would hold the SQLite write lock (BEGIN IMMEDIATE).
@pytest.fixture
def gateway_client(batch_files_tmp):
    return TestClient(create_app())


@pytest.mark.django_db(transaction=True)
def test_upload_and_list_files(gateway_client) -> None:
    files = {
        "file": ("batch.jsonl", io.BytesIO(b"{}\n"), "application/jsonl"),
    }
    data = {"purpose": "batch"}
    response = gateway_client.post("/v1/files", data=data, files=files)
    assert response.status_code == 200
    file_id = response.json()["id"]

    listed = gateway_client.get("/v1/files")
    assert listed.status_code == 200
    ids = {item["id"] for item in listed.json()["data"]}
    assert file_id in ids


@pytest.mark.django_db(transaction=True)
def test_create_batch_endpoint(gateway_client) -> None:
    upload = gateway_client.post(
        "/v1/files",
        data={"purpose": "batch"},
        files={"file": ("in.jsonl", io.BytesIO(b"{}\n"), "application/jsonl")},
    )
    file_id = upload.json()["id"]
    create = gateway_client.post(
        "/v1/batches",
        json={
            "input_file_id": file_id,
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
        },
    )
    assert create.status_code == 200
    body = create.json()
    assert body["object"] == "batch"
    assert body["status"] == "validating"
    assert body["input_file_id"] == file_id
    assert body["request_counts"] == {"total": 0, "completed": 0, "failed": 0}


@pytest.mark.ticket("MLX-260")
@pytest.mark.ac("AC3")
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize("path", ["/v1/files", "/v1/batches"])
def test_ac3_the_lists_have_an_end(gateway_client, path) -> None:
    """The OpenAI library asks for the next page until ``has_more`` is false."""
    for _ in range(3):
        upload = {"file": ("in.jsonl", io.BytesIO(b"{}"), "application/jsonl")}
        file_id = gateway_client.post("/v1/files", data={"purpose": "batch"}, files=upload).json()["id"]
        gateway_client.post("/v1/batches", json={"input_file_id": file_id, "endpoint": "/v1/chat/completions"})
    everything = [item["id"] for item in gateway_client.get(path).json()["data"]]
    first = gateway_client.get(path, params={"limit": 2}).json()
    assert (first["first_id"], first["last_id"], first["has_more"]) == (everything[0], everything[1], True)
    last = gateway_client.get(path, params={"limit": 2, "after": first["last_id"]}).json()
    assert ([item["id"] for item in last["data"]], last["has_more"]) == (everything[2:], False)
    nothing = gateway_client.get(path, params={"after": "unknown"}).json()
    assert (nothing["data"], nothing["last_id"], nothing["has_more"]) == ([], None, False)
