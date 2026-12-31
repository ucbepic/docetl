import locale
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from docetl.utils import load_config
from server.app.routes import filesystem

# "→" is outside the Windows code pages, "é" is encoded differently there
PROMPT = "Summarize each résumé → one sentence"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("DOCETL_HOME_DIR", str(tmp_path))
    app = FastAPI()
    app.include_router(filesystem.router, prefix="/fs")
    return TestClient(app)


@pytest.mark.parametrize("prompt", ["Summarize each résumé", PROMPT])
def test_saved_pipeline_config_is_readable_by_the_runner(
    client: TestClient, prompt: str
) -> None:
    response = client.post(
        "/fs/write-pipeline-config",
        json={
            "namespace": "team",
            "name": "pipeline",
            "config": f'system_prompt: "{prompt}"\n',
            "input_path": "",
            "output_path": "",
        },
    )

    assert response.status_code == 200
    assert load_config(response.json()["filePath"]) == {"system_prompt": prompt}


def test_workspace_round_trips_non_ascii_text(client: TestClient) -> None:
    content = f"title: {PROMPT}\n"

    response = client.post("/fs/workspace/team", json={"content": content})

    assert response.status_code == 200
    assert client.get("/fs/workspace/team").json() == {"content": content}


def test_workspace_saved_in_locale_encoding_still_loads(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(locale, "getpreferredencoding", lambda *args: "cp1252")
    workspace = tmp_path / ".docetl" / "team" / "workspace.yaml"
    workspace.parent.mkdir(parents=True)
    workspace.write_bytes("title: Résumés\n".encode("cp1252"))

    response = client.get("/fs/workspace/team")

    assert response.status_code == 200
    assert response.json() == {"content": "title: Résumés\n"}
