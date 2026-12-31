"""convert_val keeps the case of object field names and enum values."""

from docetl.operations.utils.validation import convert_val, validate_output_types


def test_object_field_names_keep_their_case():
    assert convert_val("{firstName: string, lastName: string}") == {
        "type": "object",
        "properties": {
            "firstName": {"type": "string"},
            "lastName": {"type": "string"},
        },
        "required": ["firstName", "lastName"],
        "additionalProperties": False,
    }


def test_list_of_objects_keeps_field_names():
    schema = convert_val("list[{personName: string, Age: int}]")
    assert schema["items"]["required"] == ["personName", "Age"]


def test_enum_values_keep_their_case():
    assert convert_val("enum[Positive, Negative, Neutral]") == {
        "type": "string",
        "enum": ["Positive", "Negative", "Neutral"],
    }


def test_type_names_stay_case_insensitive():
    assert convert_val("List[String]") == {"type": "array", "items": {"type": "string"}}
    assert convert_val("{count: INT}")["properties"] == {"count": {"type": "integer"}}
    assert convert_val("ENUM[yes, no]") == {"type": "string", "enum": ["yes", "no"]}


def test_output_with_declared_field_names_and_enum_values_is_valid():
    output_schema = {"person": "{firstName: string}", "label": "enum[Yes, No]"}
    output = {"person": {"firstName": "Ada"}, "label": "Yes"}
    assert validate_output_types(output, output_schema) == (True, [])
