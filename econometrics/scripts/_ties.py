"""Printing a number so that the reader can round it again (v2.12.33).

A number printed to a few digits is often rounded once more by whoever quotes it: 0.7575 becomes 75.8%, 0.725 becomes
0.73. When the last digit printed is a 5 that rounding put there, the text does not say on which side of the half the
value is: 0.725 is what 0.72482 prints, and to two decimals that is 0.72, not 0.73. In seven of the validation sessions
of v2.12.24 to v2.12.31 the answer had a last digit wrong, and in the seven the number printed ended like that.

shown(v, show, d) is show(v, d), except for such a number, which gets the digits it takes to show the side: 0.72482
prints as 0.7248 and 0.757506 as 0.75751. The rule reads the text, with no tolerance to choose:

  * the number printed ends in a 5, or in a 5 and zeros (0.450 is what 0.4496 prints);
  * the 5 is a decimal, or has another digit before it (a 5 printed for 4.9996 is left alone).

Digits are added one at a time until the text no longer ends like that, at most MAX_MORE of them. When every one of
those texts does, the shortest longer one that is not above the value is printed (its last 5, rounded up, is right):
0.7245 to 3 decimals prints as 0.7245 (0.725 would read as 0.73) and 6/11 = 0.545454... to 4 as 0.54545. When none says
more than the first, the first is: 0.725, and 0.72500000001, too near the half for them to tell.
Rounding the text again, a 5 up, to any smaller number of its digits, gives what rounding the value would, but for a value
that near a half and for the lone 5 of 4.9996. For a value that is itself a half (0.725) the convention decides.
"""
from __future__ import annotations

MAX_MORE = 4


def _ends_in_a_tie(text: str) -> bool:
    mantissa = text.lower().partition("e")[0].lstrip("+-")
    whole, _, decimals = mantissa.partition(".")
    if decimals.rstrip("0"):
        return decimals.rstrip("0").endswith("5")
    digits = whole.lstrip("0").rstrip("0")
    return len(digits) >= 2 and digits.endswith("5")


def shown(v: float, show, d: int) -> str:
    """show(v, d), with up to MAX_MORE digits more when that text ends in a 5 that rounding put there; show(v, k)
    is the text of v to k digits."""
    texts = [show(v, d)] + [show(v, k) for k in range(d + 1, d + MAX_MORE + 1)]
    for text in texts:
        if not _ends_in_a_tie(text):
            return text
    first, last = float(texts[0]), abs(float(texts[-1]))
    return next((text for text in texts[1:] if float(text) != first and abs(float(text)) <= last), texts[0])


def fixed(v: float, d: int) -> str:
    """v to d decimals (f"{v:.4f}"), with the side of a tie shown."""
    return shown(float(v), lambda x, k: f"{x:.{k}f}", d)


def general(v: float, d: int) -> str:
    """v to d significant digits (f"{v:.4g}"), with the side of a tie shown."""
    return shown(float(v), lambda x, k: f"{x:.{k}g}", d)
