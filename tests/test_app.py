from pathlib import Path

from fastapi.testclient import TestClient

import app as redaction_app


def test_api_loads_once_and_returns_only_masked_text(monkeypatch):
    loads = []
    messages = []

    def load(*args, **kwargs):
        loads.append(kwargs)

        def detect(text):
            messages.append(text)
            return [{"text": "Rahul", "label": "PERSON"}]

        return detect

    monkeypatch.setattr(redaction_app, "load_qwen", load)
    app = redaction_app.create_app(Path("model"), Path("adapter"))
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        for text, expected in (
            ("Hi Rahul!", "Hi [PERSON]!"),
            ("Rahul Rahul", "[PERSON] [PERSON]"),
        ):
            response = client.post("/redact", json={"text": text})
            assert response.status_code == 200
            assert response.json() == {"masked_text": expected}
        assert client.post("/redact", json={"text": ""}).json() == {"masked_text": ""}
        assert client.post("/redact", json={"text": "a" * 20001}).status_code == 422
        assert client.post("/redact", json={"text": 42}).status_code == 422
    assert len(loads) == 1
    assert loads[0]["instructions"] == redaction_app.REDACTION_ONLY_INSTRUCTIONS
    assert messages == ["Hi Rahul!", "Rahul Rahul"]


def test_api_discards_invalid_model_output(monkeypatch):
    monkeypatch.setattr(
        redaction_app, "load_qwen", lambda *args, **kwargs: lambda _: "Here is advice"
    )
    with TestClient(redaction_app.create_app(Path("model"), Path("adapter"))) as client:
        response = client.post("/redact", json={"text": "Please help me"})
        assert response.status_code == 422
        assert response.json() == {
            "detail": "Redaction failed. Shorten or revise the message and try again."
        }


def test_terminal_loop_redacts_multiple_messages_and_quits(monkeypatch, capsys):
    inputs = iter(["Hi Rahul!", "Rahul Rahul", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    redaction_app.chat(lambda _: [{"text": "Rahul", "label": "PERSON"}])
    assert capsys.readouterr().out == "Hi [PERSON]!\n[PERSON] [PERSON]\n"


def test_cloud_access_requires_credentials_but_health_probes_do_not(monkeypatch):
    monkeypatch.setattr(redaction_app, "load_qwen", lambda *a, **kw: lambda _: [])
    app = redaction_app.create_app(
        Path("model"), Path("adapter"), device="cpu", access_password="test-only-secret"
    )
    with TestClient(app) as client:
        assert client.get("/health/ready").json() == {"status": "ready"}
        assert client.get("/").status_code == 401
        assert client.get("/docs").status_code == 404
        assert client.post("/redact", json={"text": "hello"}).status_code == 401
        assert (
            client.post(
                "/redact", json={"text": "hello"}, auth=("chhupi", "wrong")
            ).status_code
            == 401
        )
        assert client.get("/", auth=("chhupi", "test-only-secret")).status_code == 200
        assert client.post(
            "/redact", json={"text": "hello"}, auth=("chhupi", "test-only-secret")
        ).json() == {"masked_text": "hello"}
