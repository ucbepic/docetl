"""Check the schema sent to the provider without making any API calls."""

from types import SimpleNamespace

import pytest

from docetl.operations.map import MapOperation
from docetl.operations.utils import api
from docetl.operations.utils.validation import convert_dict_schema_to_list_schema


@pytest.fixture
def request_schema(monkeypatch):
    runner = SimpleNamespace(
        config={}, is_cancelled=False, blocking_acquire=lambda *args, **kwargs: None
    )
    wrapper = api.APIWrapper(runner)
    monkeypatch.setattr(api, "completion", lambda **kwargs: kwargs)
    monkeypatch.setattr(api, "truncate_messages", lambda messages, model: messages)
    monkeypatch.setattr(api, "approx_count_tokens", lambda messages: 0)

    def get_schema(output, *, structured=False, batch=False, subset=None):
        schema = subset or output["schema"]
        request = wrapper._call_llm_with_cache(
            "gpt-4o-mini",
            "batch map" if batch else "parallel_map" if subset else "map",
            [{"role": "user", "content": "Extract the invoice."}],
            convert_dict_schema_to_list_schema(schema) if batch else schema,
            op_config={"output": output},
            use_structured_output=structured,
        )
        if structured:
            return request["response_format"]["json_schema"]["schema"]
        return request["tools"][0]["function"]["parameters"]

    return get_schema


@pytest.mark.parametrize("structured", [False, True])
def test_optional_field_descriptions(request_schema, structured):
    output = {"schema": {"amount": "number", "items": "list[string]"}}
    original = request_schema(output, structured=structured)
    described = request_schema(
        {**output, "descriptions": {"amount": "Total in USD, including tax."}},
        structured=structured,
    )
    assert described["properties"]["amount"].pop("description") == (
        "Total in USD, including tax."
    )
    assert described == original
    assert original["properties"]["amount"] == {"type": "number"}


def test_batch_describes_each_result(request_schema):
    output = {
        "schema": {"amount": "number"},
        "descriptions": {"amount": "Total in USD."},
    }
    results = request_schema(output, batch=True)["properties"]["results"]
    assert results["items"]["properties"]["amount"] == {
        "type": "number",
        "description": "Total in USD.",
    }


def test_parallel_map_only_describes_requested_fields(request_schema):
    output = {
        "schema": {"amount": "number", "vendor": "string"},
        "descriptions": {"amount": "Total in USD.", "vendor": "Company name."},
    }
    schema = request_schema(output, subset={"vendor": "string"})
    assert schema["required"] == ["vendor"]
    assert schema["properties"] == {
        "vendor": {"type": "string", "description": "Company name."}
    }


@pytest.mark.parametrize(
    "descriptions", ["amount", {"total": "Total"}, {"amount": 42}, {"amount": " "}]
)
def test_invalid_descriptions_fail_before_execution(descriptions):
    with pytest.raises(ValueError, match="descriptions"):
        MapOperation.schema(
            name="invoice",
            prompt="Extract {{ input.text }}",
            output={"schema": {"amount": "number"}, "descriptions": descriptions},
        )
