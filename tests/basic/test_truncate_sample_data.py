import pytest

from docetl.utils import count_tokens, truncate_sample_data

MODEL = "gpt-4o"


@pytest.mark.parametrize("budget", [0, 10, 20, 21, 100])
def test_truncation_stays_near_the_budget(budget):
    data = {"body": "word " * 3000}

    result = truncate_sample_data(data, budget, [["body"]], MODEL)

    assert "truncated content" in result["body"]
    assert count_tokens(result["body"], MODEL) <= max(budget, 10)


def test_field_after_the_budget_is_used_up_is_not_sent_whole():
    data = {"first": "alpha " * 50, "second": "beta " * 3000}
    budget = count_tokens('"first": "' + data["first"] + '"', MODEL) + 5

    result = truncate_sample_data(data, budget, [["first"], ["second"]], MODEL)

    assert result["first"] == data["first"]
    assert count_tokens(result["second"], MODEL) <= 10
