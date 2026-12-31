from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.app.routes import filesystem


@pytest.fixture
def storage_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DOCETL_HOME_DIR", str(tmp_path))
    root = tmp_path / ".docetl"
    root.mkdir()
    return root


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(filesystem.router, prefix="/fs")
    return TestClient(app)


def read_page(client: TestClient, path: Path, page: int, **params: int) -> dict:
    response = client.get(
        "/fs/read-file-page", params={"path": str(path), "page": page, **params}
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_character_on_the_page_boundary(client: TestClient, storage_root: Path) -> None:
    # "é" is two bytes: the last of page 0 and the first of page 1
    text = "a" * 499_999 + "é" + "b" * 10
    path = storage_root / "data.json"
    path.write_bytes(text.encode("utf-8"))

    first = read_page(client, path, 0)
    second = read_page(client, path, 1)

    assert first["content"] + second["content"] == text
    assert first["hasMore"] is True
    assert second["hasMore"] is False


@pytest.mark.parametrize("chunk_size", range(1, 9))
def test_pages_join_to_the_file_content(
    client: TestClient, storage_root: Path, chunk_size: int
) -> None:
    text = "aé€😀b€é"  # characters of one to four bytes
    path = storage_root / "data.json"
    path.write_bytes(text.encode("utf-8"))

    pages = [read_page(client, path, 0, chunk_size=chunk_size)]
    while pages[-1]["hasMore"]:
        pages.append(read_page(client, path, len(pages), chunk_size=chunk_size))

    assert "".join(page["content"] for page in pages) == text


def test_no_further_page_after_non_ascii_content(
    client: TestClient, storage_root: Path
) -> None:
    path = storage_root / "data.json"
    path.write_bytes('[{"name": "café"}]'.encode("utf-8"))

    assert read_page(client, path, 0)["hasMore"] is False
