import pytest

from tools import safe_calculate


@pytest.mark.parametrize("expr,expected", [("48000 / 4", "12000.0"), ("2 ** 10", "1024"), ("-3 + 5 % 2", "-2")])
def test_arithmetic(expr, expected):
    assert safe_calculate(expr) == expected


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "open('x')", "a + 1", "(1).__class__"])
def test_rejects_code(expr):
    assert safe_calculate(expr).startswith("Could not evaluate")
