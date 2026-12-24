from docetl.base_schemas import ParsingTool
from docetl.dataset import DataLoader


def test_parsing_keeps_row_order():
    slow_first = ParsingTool(
        name="slow_first",
        function_code="""
def slow_first(item):
    import time

    time.sleep(0.2 if item["id"] == 0 else 0)
    return [{"part": 0}, {"part": 1}]
""",
    )
    loader = DataLoader(
        None,
        "memory",
        [{"id": 0}, {"id": 1}],
        parsing=[{"function": "slow_first"}],
        user_defined_parsing_tool_map={"slow_first": slow_first},
    )

    rows = loader.load()

    assert [(row["id"], row["part"]) for row in rows] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
