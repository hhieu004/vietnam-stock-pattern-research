"""Research-period policy and strict cutoff validation (fail-closed).

A cutoff is accepted only if it is an unambiguous calendar date inside the research window
[EARLIEST_CUTOFF, RESEARCH_CUTOFF]. Anything else (None, NaN, NaT, numbers, booleans, non-ISO strings,
timestamps with a time-of-day or a time zone, impossible dates, dates in the locked holdout) raises
CutoffError before any input is touched. Callers must validate the cutoff first, then open inputs.
"""
from __future__ import annotations

import datetime as _dt
import re

import pandas as pd

RESEARCH_CUTOFF = pd.Timestamp("2023-12-29")   # last session before the locked 2024-01-01 holdout
EARLIEST_CUTOFF = pd.Timestamp("2009-10-28")   # first session of the CafeF research file
ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", re.ASCII)


class GuardError(Exception):
    """Base class: an input or argument was refused by the guard."""


class CutoffError(GuardError, ValueError):
    """Invalid, missing or out-of-window cutoff."""


class InputRejected(GuardError):
    """An input file failed manifest, path, checksum, schema or date validation."""


def parse_iso_date(s, what: str = "date") -> pd.Timestamp:
    """Strict 'YYYY-MM-DD' -> Timestamp; anything else raises CutoffError."""
    if not isinstance(s, str) or not ISO_DATE.fullmatch(s):
        raise CutoffError(f"{what} must be an ISO 'YYYY-MM-DD' string, got {s!r}")
    try:
        d = _dt.datetime.strptime(s, "%Y-%m-%d")
    except ValueError as e:
        raise CutoffError(f"{what} {s!r} is not a valid calendar date") from e
    return pd.Timestamp(d)


def check_cutoff(cutoff) -> pd.Timestamp:
    """Validate a research cutoff; returns a tz-naive midnight Timestamp inside the research window."""
    if isinstance(cutoff, str):
        c = parse_iso_date(cutoff, "cutoff")
    elif isinstance(cutoff, (pd.Timestamp, _dt.datetime)):
        if pd.isna(cutoff):
            raise CutoffError("cutoff is NaT")
        c = pd.Timestamp(cutoff)
        if c.tzinfo is not None:
            raise CutoffError(f"cutoff must be tz-naive, got {c}")
        if c != c.normalize():
            raise CutoffError(f"cutoff must be a calendar date without time-of-day, got {c}")
    elif isinstance(cutoff, _dt.date):
        c = pd.Timestamp(cutoff)
    else:
        # None, NaN, numpy datetime64 (incl. NaT), numbers, booleans and anything else are refused
        raise CutoffError(f"cutoff must be an ISO date string, datetime.date or Timestamp, got {type(cutoff).__name__}: {cutoff!r}")
    if c > RESEARCH_CUTOFF:
        raise CutoffError(f"cutoff {c.date()} is after the research cutoff {RESEARCH_CUTOFF.date()}: holdout is locked")
    if c < EARLIEST_CUTOFF:
        raise CutoffError(f"cutoff {c.date()} is before the research window start {EARLIEST_CUTOFF.date()}")
    return c
