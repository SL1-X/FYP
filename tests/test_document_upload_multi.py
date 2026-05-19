import io

from flask import Flask

from app.blueprints.document import bp as document_bp


def _build_test_app():
    app = Flask(__name__)
    app.register_blueprint(document_bp)
    app.config["TESTING"] = True
    return app


def test_api_upload_supports_multiple_files(monkeypatch):
    app = _build_test_app()
    upload_calls = []
    process_calls = []

    def fake_upload(kb_id, file_data, filename):
        upload_calls.append((kb_id, filename, file_data))
        return {"id": f"doc-{len(upload_calls)}", "name": filename}

    def fake_process(doc_id):
        process_calls.append(doc_id)

    monkeypatch.setattr("app.blueprints.document.document_service.upload", fake_upload)
    monkeypatch.setattr("app.blueprints.document.document_service.process", fake_process)

    client = app.test_client()
    response = client.post(
        "/api/v1/knowledgebases/kb-1/documents",
        data={
            "files": [
                (io.BytesIO(b"alpha"), "a.txt"),
                (io.BytesIO(b"beta"), "b.md"),
            ]
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["code"] == 200
    assert payload["data"]["total_count"] == 2
    assert payload["data"]["success_count"] == 2
    assert payload["data"]["failed_count"] == 0
    assert len(payload["data"]["items"]) == 2
    assert [item["id"] for item in payload["data"]["items"]] == ["doc-1", "doc-2"]
    assert [call[1] for call in upload_calls] == ["a.txt", "b.md"]
    assert process_calls == ["doc-1", "doc-2"]


def test_api_upload_rejects_custom_name_in_batch(monkeypatch):
    app = _build_test_app()
    client = app.test_client()

    response = client.post(
        "/api/v1/knowledgebases/kb-1/documents",
        data={
            "name": "Unified name",
            "files": [
                (io.BytesIO(b"alpha"), "a.txt"),
                (io.BytesIO(b"beta"), "b.md"),
            ],
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    payload = response.get_json()
    assert payload["code"] == 400
    assert "Batch upload does not support a single custom document name" in payload["message"]


def test_api_upload_keeps_single_file_compatibility(monkeypatch):
    app = _build_test_app()

    def fake_upload(kb_id, file_data, filename):
        return {"id": "doc-1", "name": filename}

    monkeypatch.setattr("app.blueprints.document.document_service.upload", fake_upload)
    monkeypatch.setattr(
        "app.blueprints.document.document_service.process", lambda doc_id: None
    )

    client = app.test_client()
    response = client.post(
        "/api/v1/knowledgebases/kb-1/documents",
        data={"file": (io.BytesIO(b"alpha"), "a.txt"), "name": "my_doc"},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["code"] == 200
    assert payload["data"]["id"] == "doc-1"
    assert payload["data"]["name"] == "my_doc.txt"
    assert payload["data"]["auto_process_started"] is True
