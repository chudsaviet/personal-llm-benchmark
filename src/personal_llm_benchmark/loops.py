"""Detect a reply stuck in a loop, from its text as it is streamed.

Badly quantized models often end up repeating the same tokens until ``max_tokens``.

The rule is strict on purpose. Stopping a good reply throws away its answer, while a
missed loop only wastes time until ``max_tokens``. So only exact repetition counts: the
text so far must END in one block repeated at least ``MIN_REPEATS`` times over at least
``MIN_LOOP_CHARS`` characters. Repetition that the reply has moved on from does not
count. A loop whose text keeps changing, such as one that counts up, is not found, and
neither is one whose block is longer than ``WINDOW_CHARS / MIN_REPEATS`` characters.
"""

from __future__ import annotations

# Both must be reached. The length lets through long runs of zeros or spaces, tables with
# identical rows and a 100x100 zero matrix (50000 characters as "0.0, "); the count lets
# through a passage redrafted word for word.
MIN_LOOP_CHARS = 56000  # about 14000 tokens of prose
MIN_REPEATS = 10
# Only this much of the end of the text is looked at. Must be at least MIN_LOOP_CHARS, or
# no loop is ever found.
WINDOW_CHARS = 64000
CHECK_EVERY_CHARS = 2000


def loop_period(text: str) -> int | None:
    """The length of the block ``text`` ends in repeats of, or None if it is no loop."""
    # The KMP prefix function of the reversed text: a prefix of length n whose longest
    # border is b repeats with period n - b. Prefixes of the reversed text are the
    # endings of the text, so one linear pass tries every ending and every period.
    rev = text[::-1]
    borders = [0] * len(rev)
    border = 0
    for i in range(1, len(rev)):
        while border and rev[i] != rev[border]:
            border = borders[border - 1]
        if rev[i] == rev[border]:
            border += 1
        borders[i] = border
        length = i + 1
        period = length - border
        if length >= MIN_LOOP_CHARS and length >= MIN_REPEATS * period:
            return period
    return None


class LoopDetector:
    """Fed one stream of text piece by piece; says when it has started to loop."""

    def __init__(self) -> None:
        self._tail = ""
        self._new: list[str] = []
        self._new_chars = 0

    def feed(self, piece: str) -> bool:
        """Add ``piece``. True when the text now ends in a loop (checked only every
        ``CHECK_EVERY_CHARS`` characters)."""
        self._new.append(piece)
        self._new_chars += len(piece)
        if self._new_chars < CHECK_EVERY_CHARS:
            return False
        self._tail = (self._tail + "".join(self._new))[-WINDOW_CHARS:]
        self._new.clear()
        self._new_chars = 0
        return loop_period(self._tail) is not None
