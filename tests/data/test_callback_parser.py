"""Unit tests for the R-syntax helpers of the callback-string parser (registry.py)."""

from __future__ import annotations

import pytest

from pricu.data.callbacks.registry import (
    _NAMESPACE,
    _convert_r_c_calls,
    _find_equals_pos,
    _find_matching_paren,
    _preprocess,
    _r_c,
    _r_key_to_py_str,
    _split_r_args,
    parse_callback,
)


class TestRC:
    def test_positional_only(self) -> None:
        assert _r_c(1, 2, 3) == [1, 2, 3]

    def test_named_only_strips_backtick_prefix(self) -> None:
        assert _r_c(_bq_225792="a", _bq_abc="b", plain="c") == {
            225792: "a",
            "abc": "b",
            "plain": "c",
        }

    def test_mixed_keys_positions(self) -> None:
        assert _r_c("x", "y", k=1) == {0: "x", 1: "y", "k": 1}

    def test_empty(self) -> None:
        assert _r_c() == {}


class TestFindMatchingParen:
    def test_nested(self) -> None:
        s = "f(a, g(b), c)"
        assert _find_matching_paren(s, 1) == len(s) - 1

    @pytest.mark.parametrize(
        "s",
        [
            "f('a)b', 1)",
            'f("a)b", 1)',
            "f('it\\'s)', 1)",
            'f("say \\")", 1)',
            "f(`a)b`, 1)",
        ],
    )
    def test_parens_inside_quotes_are_ignored(self, s: str) -> None:
        assert _find_matching_paren(s, 1) == len(s) - 1

    def test_unmatched_raises(self) -> None:
        with pytest.raises(ValueError, match="Unmatched parenthesis at position 1"):
            _find_matching_paren("f(a, (b)", 1)


class TestSplitRArgs:
    def test_nested_parens_keep_commas(self) -> None:
        assert _split_r_args("a, f(b, c), d") == ["a", "f(b, c)", "d"]

    def test_quoted_commas_and_escapes(self) -> None:
        inner = "'a,b', \"c,\\\"d\", 'e\\'f', `g,h` = 1"
        assert _split_r_args(inner) == ["'a,b'", '"c,\\"d"', "'e\\'f'", "`g,h` = 1"]

    def test_empty_parts_dropped(self) -> None:
        assert _split_r_args("a, , b,") == ["a", "b"]


class TestFindEqualsPos:
    def test_assignment(self) -> None:
        assert _find_equals_pos("k = 1") == 2

    @pytest.mark.parametrize("s", ["a == b", "a != b", "a <= b", "a >= b"])
    def test_comparisons_are_not_assignments(self, s: str) -> None:
        assert _find_equals_pos(s) is None

    def test_equals_inside_strings_or_brackets(self) -> None:
        assert _find_equals_pos("'a=b'") is None
        assert _find_equals_pos('"a=b"') is None
        assert _find_equals_pos("f(a = 1)") is None
        assert _find_equals_pos("x[a = 1]") is None
        assert _find_equals_pos("`a=b`") is None

    def test_escapes_inside_strings(self) -> None:
        s = "'it\\'s=' = 1"
        assert _find_equals_pos(s) == s.index(" = ") + 1
        s = '"q\\"=" = 2'
        assert _find_equals_pos(s) == s.index(" = ") + 1


class TestRKeyToPyStr:
    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("`a b`", "'a b'"),
            ("'x'", "'x'"),
            ('"y"', '"y"'),
            ("abc", "'abc'"),
            ("`it's`", "'it\\'s'"),
        ],
    )
    def test_keys(self, key: str, expected: str) -> None:
        assert _r_key_to_py_str(key) == expected


class TestConvertRCCalls:
    def test_named_and_positional(self) -> None:
        assert _convert_r_c_calls("f(c(a = 1, 'b' = 2))") == "f({'a': 1, 'b': 2})"
        assert _convert_r_c_calls("f(c(1, 2))") == "f([1, 2])"

    def test_mixed_falls_back_to_r_c(self) -> None:
        assert _convert_r_c_calls("f(c(1, a = 2))") == "f(_r_c(1, a = 2))"

    def test_empty_falls_back_to_r_c(self) -> None:
        assert _convert_r_c_calls("c()") == "_r_c()"

    def test_unmatched_paren_left_as_is(self) -> None:
        assert _convert_r_c_calls("f(c(1, 2") == "f(c(1, 2"

    def test_c_inside_identifier_untouched(self) -> None:
        assert _convert_r_c_calls("abc(1)") == "abc(1)"


class TestParseCallbackEdgeCases:
    def test_mixed_c_call_evaluates_through_r_c(self) -> None:
        # positional elements keep their position as key, as R's c() does by index
        expr = _preprocess("c('x', `5` = 'y', a = 1L)")
        assert eval(expr, dict(_NAMESPACE)) == {0: "x", 5: "y", "a": 1}  # noqa: S307

    def test_non_callable_result_raises(self) -> None:
        with pytest.raises(ValueError, match="did not evaluate to a callable"):
            parse_callback("1L")
