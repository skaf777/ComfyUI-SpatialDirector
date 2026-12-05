"""Shared numeric text for every SpatialDirector report.

The functions never change a measured value. They only choose how many digits are printed
and keep a nonzero quantity from being displayed as a zero. A value that would round to zero
at the requested precision is written as a bound, for example ``<0.01 m`` or ``<0.1%``.
"""


def number(value, digits=2):
    """Fixed-point text with trailing zeros removed; zero is always written as ``0``."""
    if value is None:
        return None
    text = f'{float(value):.{digits}f}'
    if '.' in text:
        text = text.rstrip('0').rstrip('.')
    if text in ('-0', ''):
        text = '0'
    return text


def quantity(value, digits, unit):
    """Number with a unit, using a bound instead of zero for a nonzero rounded value."""
    value = float(value)
    text = number(value, digits)
    if text == '0' and value != 0.0:
        return f'<{10 ** -digits:.{digits}f}{unit}'
    return text + unit


def metres(value):
    return quantity(value, 2, ' m')


def metre_range(first, second):
    """One unit for a range: ``1.9–3.6 m``, with a bound for a rounded nonzero end."""
    return f'{quantity(first, 2, "")}–{metres(second)}'


def percent(value, digits=None):
    if digits is None:
        digits = 1 if abs(value) < 1 else 0
    return quantity(value, digits, '%')


def degrees(value, digits=0):
    return quantity(value, digits, '°')
