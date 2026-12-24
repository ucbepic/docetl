import csv
import json

import yaml
from rich.console import Console

from docetl.dataset import DataLoader
from docetl.runner import save_output
from docetl.utils import extract_output_from_json, load_config


UNICODE_TEXT = "你好 € café"


def test_json_dataset_reads_utf8_bom(tmp_path):
    path = tmp_path / "input.json"
    records = [{"text": UNICODE_TEXT}]
    path.write_text(
        json.dumps(records, ensure_ascii=False),
        encoding="utf-8-sig",
    )

    loader = DataLoader(None, "file", str(path))

    assert loader.load() == records


def test_csv_dataset_reads_utf8_bom_and_counts_rows(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text(f"text\n{UNICODE_TEXT}\n", encoding="utf-8-sig")
    loader = DataLoader(None, "file", str(path))

    assert loader.load() == [{"text": UNICODE_TEXT}]
    assert loader.count() == 1


def test_load_config_reads_utf8_bom(tmp_path):
    path = tmp_path / "pipeline.yaml"
    path.write_text(
        f'default_model: gpt-4o-mini\nnote: "{UNICODE_TEXT}"\n',
        encoding="utf-8-sig",
    )

    assert load_config(str(path))["note"] == UNICODE_TEXT


def test_extract_output_reads_utf8_bom(tmp_path):
    config_path = tmp_path / "pipeline.yaml"
    output_path = tmp_path / "output.json"
    records = [{"text": UNICODE_TEXT}]
    config_path.write_text(
        f'note: "{UNICODE_TEXT}"\n'
        "pipeline:\n"
        "  steps:\n"
        "    - operations: [final]\n"
        "operations:\n"
        "  - name: final\n"
        "    output:\n"
        "      schema:\n"
        "        text: string\n",
        encoding="utf-8-sig",
    )
    output_path.write_text(
        json.dumps(records, ensure_ascii=False),
        encoding="utf-8-sig",
    )

    assert extract_output_from_json(str(config_path), str(output_path)) == records


def test_save_output_writes_unicode_as_utf8(tmp_path):
    records = [{"text": UNICODE_TEXT}]
    console = Console(quiet=True)
    json_path = tmp_path / "output.json"
    csv_path = tmp_path / "output.csv"

    save_output(records, str(json_path), console)
    save_output(records, str(csv_path), console)

    json_text = json_path.read_text(encoding="utf-8")
    assert UNICODE_TEXT in json_text
    assert json.loads(json_text) == records
    with csv_path.open(encoding="utf-8", newline="") as file:
        assert list(csv.DictReader(file)) == records


def test_checkpoint_store_roundtrips_unicode_utf8(tmp_path):
    from docetl.checkpoint import CheckpointStore

    store = CheckpointStore(str(tmp_path), {"step1": {"op1": "hash1"}})
    records = [{"text": UNICODE_TEXT}]

    store.save("step1", "op1", records)
    assert store.load("step1", "op1") == records

    batch_path = store.flush_batch("op1", 0, records)
    with open(batch_path, "r", encoding="utf-8") as fh:
        assert json.load(fh) == records


def test_extract_output_from_json_when_last_step_is_an_equijoin(tmp_path):
    output_path = tmp_path / "output.json"
    output_path.write_text(json.dumps([{"id": 1, "extra": 2}]), encoding="utf-8")
    config = {
        "operations": [
            {"name": "match", "type": "equijoin", "output": {"schema": {"id": "int"}}}
        ],
        "pipeline": {
            "steps": [{"operations": [{"match": {"left": "a", "right": "b"}}]}],
            "output": {"path": str(output_path)},
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert extract_output_from_json(str(config_path)) == [{"id": 1}]
