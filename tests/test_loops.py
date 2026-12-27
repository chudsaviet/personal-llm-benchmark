import random

import pytest

from personal_llm_benchmark import loops
from personal_llm_benchmark.loops import (
    CHECK_EVERY_CHARS,
    MIN_LOOP_CHARS,
    MIN_REPEATS,
    WINDOW_CHARS,
    LoopDetector,
    loop_period,
)


def chars_until_loop(text: str, piece_chars: int = 4) -> int | None:
    detector = LoopDetector()
    for start in range(0, len(text), piece_chars):
        if detector.feed(text[start : start + piece_chars]):
            return start + piece_chars
    return None


def prose(words: int, seed: int = 1) -> str:
    rng = random.Random(seed)
    vocabulary = ["tea", "the", "water", "boils", "at", "a", "steady", "heat", "and", "leaf"]
    return " ".join(rng.choice(vocabulary) for _ in range(words))


def matrix(size: int, zero: str = "0") -> str:
    return "[" + ",\n ".join("[" + ", ".join([zero] * size) + "]" for _ in range(size)) + "]"


@pytest.mark.parametrize("piece_chars", [1, 4, 1999, 5000])
@pytest.mark.parametrize("block", ["x", "0, ", "Wait, let me check again. "])
def test_short_block_repeated_is_found_soon_after_the_minimum_length(block, piece_chars):
    start = prose(1000)
    text = start + block * (2 * MIN_LOOP_CHARS // len(block))
    found = chars_until_loop(text, piece_chars)
    assert found is not None
    least = len(start) + MIN_LOOP_CHARS
    assert least <= found <= least + CHECK_EVERY_CHARS + 2 * piece_chars


@pytest.mark.parametrize("piece_chars", [1, 4, 1999, 5000])
def test_longest_block_repeated_is_found_after_the_minimum_repeats(piece_chars):
    block = prose(2000)[: WINDOW_CHARS // MIN_REPEATS - 1] + "\n"
    least = MIN_REPEATS * len(block)
    assert MIN_LOOP_CHARS < least == WINDOW_CHARS
    start = prose(100, 2)
    found = chars_until_loop(start + block * (MIN_REPEATS + 3), piece_chars)
    assert found is not None
    least += len(start)
    assert least <= found <= least + CHECK_EVERY_CHARS + 2 * piece_chars


def test_both_minimums_are_exact():
    assert loop_period("x" * MIN_LOOP_CHARS) == 1
    assert loop_period("x" * (MIN_LOOP_CHARS - 1)) is None
    block = prose(2000)[:6000] + "\n"
    assert loop_period(block * MIN_REPEATS) == len(block)
    assert loop_period((block * MIN_REPEATS)[1:]) is None


def test_block_too_long_for_the_window_is_missed():
    block = prose(2000)
    assert MIN_REPEATS * len(block) > WINDOW_CHARS
    assert chars_until_loop(block * 12, 1000) is None


def test_a_loop_already_left_behind_in_one_piece_is_no_loop():
    looped = "Wait, let me check again. " * 3000
    assert LoopDetector().feed(looped)
    assert not LoopDetector().feed(looped + "So the answer is 42.")


@pytest.mark.parametrize("piece_chars", [4, 3001, 10**6])
@pytest.mark.parametrize(
    "text",
    [
        pytest.param(prose(6000), id="prose"),
        pytest.param(
            prose(300, 2) + (prose(2000)[:6400] + "\n") * 9 + prose(300, 3), id="redrafts"
        ),
        pytest.param(matrix(100), id="zero matrix"),
        pytest.param(matrix(100, "0.0"), id="float zero matrix"),
        pytest.param((" & ".join(["0"] * 100) + " \\\\\n") * 100, id="latex zero matrix"),
        pytest.param("| a | b |\n|---|---|\n" + "| 0 | n/a |\n" * 1000, id="table"),
        pytest.param("day,a,b,c,state\n" + "2024-01-01,0,0,0,active\n" * 1000, id="csv"),
        pytest.param("[\n" + '  {"id": null, "ok": true},\n' * 500 + "]", id="json"),
        pytest.param("\n".join(f"{i * 16:08x}  " + "00 " * 16 for i in range(500)), id="hex dump"),
        pytest.param("UklGRg" + "A" * 22000 + "Zm9v", id="base64"),
        pytest.param("+" + "-" * 78 + "+\n" + ("|" + " " * 78 + "|\n") * 100, id="ascii art"),
        pytest.param("a" + " " * 20000 + "\n" * 20000 + "b", id="whitespace"),
    ],
)
def test_legitimate_repetition_is_no_loop(text, piece_chars):
    assert chars_until_loop(text, piece_chars) is None


def test_same_result_as_trying_every_ending_and_period(monkeypatch):
    monkeypatch.setattr(loops, "MIN_LOOP_CHARS", 8)
    monkeypatch.setattr(loops, "MIN_REPEATS", 3)

    def is_loop(text: str) -> bool:
        return any(
            all(text[-i] == text[-i - period] for i in range(1, length - period + 1))
            for length in range(8, len(text) + 1)
            for period in range(1, length // 3 + 1)
        )

    rng = random.Random(1)
    seen = set()
    for _ in range(1000):
        block = "".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
        text = "".join(rng.choice("ab") for _ in range(rng.randint(0, 8)))
        text += block * rng.randint(1, 5) + rng.choice(["", "", "a", block[:2]])
        found = loop_period(text) is not None
        assert found is is_loop(text), text
        seen.add(found)
    assert seen == {True, False}
