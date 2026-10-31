"""Multiple-testing threshold policies for the point-in-time QA tests (PR 2).

STATUS: the statistical choice is NOT approved (decision D4 in docs/PHASE3A1_PIT_QA_AUDIT_AND_PLAN.md is open;
alpha/250 was explicitly not approved). There is deliberately no default policy: every PIT test function requires
a policy object, and the chosen policy and its error-rate claim are written next to every decision.

A "test" is one assessed hypothesis (one session for the calendar test; one session x check for the batch test).
Tests are numbered 1, 2, ... in time order, using only tests performed so far, so every threshold is point in time.

All error-rate statements are NOMINAL. They hold only if each p-value is valid (super-uniform under its null
hypothesis). That is NOT established for the QA tests: their nulls use estimated rates (MLE/Jeffreys snapshots,
trailing medians), parametric models (Poisson for missing counts, binomial for error counts), and ignore
cross-sectional and serial dependence and model misspecification.

Policies offered (none is a default):
  PerTestAlpha(alpha)                       threshold alpha for every test. Nominal per-test level only;
                                            NO family-wise error control.
  FixedFamilyBonferroni(alpha, family_size) Bonferroni threshold alpha / family_size, family_size fixed in advance.
                                            Nominal/conditional: FWER <= alpha only if the p-values are valid and
                                            the family is pre-specified. Tests beyond family_size are still
                                            evaluated and may be flagged, but they are OUTSIDE the declared
                                            inferential family (flag_scope 'flagged_outside_declared_family') and
                                            must not be presented as confirmed findings.
  SeenSoFarBonferroni(alpha)                threshold alpha / k for the k-th test (the convention of the Phase 3A.1
                                            pit_artefact_days). Point in time, but NO family-wise error control: the
                                            thresholds sum to about alpha * ln(n), which exceeds alpha. Provided only
                                            for comparison with that legacy convention.

Every decision carries a flag_scope: not_assessed | not_flagged | flagged_within_declared_family |
flagged_outside_declared_family | flagged_no_family_claim.

Diagnostic vs actionable: raw test outcomes are exposed only under `diag_*` names (diagnostic signals). The
actionable value (`action_*`, see actionable()) is True/False only inside a declared FixedFamilyBonferroni family
and <NA> otherwise (outside the family, no family claim, or not assessed), so summaries built from it cannot
present outside-family evidence as an in-family QA decision.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class PolicyRequired(ValueError):
    """No (or an invalid) multiple-testing policy was supplied."""


def _alpha(a) -> float:
    if isinstance(a, bool) or not isinstance(a, (int, float)) or not (0.0 < float(a) < 1.0):
        raise PolicyRequired(f"alpha must be a number in (0, 1), got {a!r}")
    return float(a)


@dataclass(frozen=True)
class PerTestAlpha:
    alpha: float

    def __post_init__(self):
        _alpha(self.alpha)

    name = "per_test_alpha"
    fwer_claim = ("nominal per-test level alpha only, conditional on valid p-values (not established for these QA "
                  "tests); no family-wise error control")

    def thresholds(self, test_index: np.ndarray) -> np.ndarray:
        return np.full(len(test_index), float(self.alpha))

    def within_family(self, test_index: np.ndarray) -> np.ndarray:
        return np.full(len(test_index), np.nan)

    def describe(self) -> dict:
        return {"policy": self.name, "alpha": self.alpha, "fwer_claim": self.fwer_claim}


@dataclass(frozen=True)
class FixedFamilyBonferroni:
    alpha: float
    family_size: int

    def __post_init__(self):
        _alpha(self.alpha)
        if isinstance(self.family_size, bool) or not isinstance(self.family_size, int) or self.family_size < 1:
            raise PolicyRequired(f"family_size must be a positive integer fixed in advance, got {self.family_size!r}")

    name = "fixed_family_bonferroni"

    @property
    def fwer_claim(self) -> str:
        return (f"nominal/conditional Bonferroni: family-wise error <= {self.alpha} over at most {self.family_size} "
                "pre-specified tests ONLY IF every p-value is valid under its null, which is not established here "
                "(estimated null rates, Poisson/binomial model assumptions, dependence, misspecification); tests "
                "beyond the declared family are outside the inferential family and are not confirmed findings")

    def thresholds(self, test_index: np.ndarray) -> np.ndarray:
        return np.full(len(test_index), float(self.alpha) / self.family_size)

    def within_family(self, test_index: np.ndarray) -> np.ndarray:
        return (np.asarray(test_index) <= self.family_size).astype(float)

    def describe(self) -> dict:
        return {"policy": self.name, "alpha": self.alpha, "family_size": self.family_size, "fwer_claim": self.fwer_claim}


@dataclass(frozen=True)
class SeenSoFarBonferroni:
    alpha: float

    def __post_init__(self):
        _alpha(self.alpha)

    name = "seen_so_far_bonferroni"
    fwer_claim = ("none: threshold alpha/k for the k-th test; the thresholds sum to about alpha*ln(n) > alpha, so the "
                  "family-wise error is NOT controlled, even nominally (legacy pit_artefact_days convention, for "
                  "comparison only)")

    def thresholds(self, test_index: np.ndarray) -> np.ndarray:
        k = np.asarray(test_index, dtype=float)
        if (k < 1).any():
            raise ValueError("test_index starts at 1")
        return float(self.alpha) / k

    def within_family(self, test_index: np.ndarray) -> np.ndarray:
        return np.full(len(test_index), np.nan)

    def describe(self) -> dict:
        return {"policy": self.name, "alpha": self.alpha, "fwer_claim": self.fwer_claim}


POLICIES = (PerTestAlpha, FixedFamilyBonferroni, SeenSoFarBonferroni)


def require_policy(policy, what: str):
    """Refuse a missing policy: the multiple-testing choice must be made explicitly by the caller."""
    if not isinstance(policy, POLICIES):
        raise PolicyRequired(f"{what}: an explicit multiple-testing policy is required "
                             f"({', '.join(p.__name__ for p in POLICIES)}); there is no default (decision D4 is open)")
    return policy


SCOPES = ("not_assessed", "not_flagged", "flagged_within_declared_family", "flagged_outside_declared_family",
          "flagged_no_family_claim")


def flag_scope(policy, assessed: np.ndarray, flagged: np.ndarray, within: np.ndarray) -> np.ndarray:
    """Inferential scope of each decision (see module docstring). `flagged` is ignored where not assessed."""
    assessed = np.asarray(assessed, bool)
    fl = np.asarray(flagged, bool) & assessed
    if isinstance(policy, FixedFamilyBonferroni):
        hit = np.where(np.asarray(within) == 1, SCOPES[2], SCOPES[3])
    else:
        hit = np.full(len(assessed), SCOPES[4])
    return np.where(~assessed, SCOPES[0], np.where(fl, hit, SCOPES[1]))


ACTION_SCOPES = ("in_declared_family", "outside_declared_family", "no_family_claim", "not_assessed")


def action_scope(policy, assessed: np.ndarray, within: np.ndarray) -> np.ndarray:
    """Whether a decision falls inside a pre-specified inferential family (FixedFamilyBonferroni only)."""
    assessed = np.asarray(assessed, bool)
    if isinstance(policy, FixedFamilyBonferroni):
        sc = np.where(np.asarray(within) == 1, ACTION_SCOPES[0], ACTION_SCOPES[1])
    else:
        sc = np.full(len(assessed), ACTION_SCOPES[2])
    return np.where(assessed, sc, ACTION_SCOPES[3])


def actionable(policy, assessed: np.ndarray, flagged: np.ndarray, within: np.ndarray):
    """Actionable decision (nullable boolean) and its action_scope.

    True / False only for assessed tests INSIDE a declared FixedFamilyBonferroni family; <NA> for tests outside the
    family, under a policy without a family claim, or not assessed. Raw (diagnostic) flags are kept separately by
    the callers; only this value may be used as a QA action, and even then its error-rate meaning is nominal and
    D4 remains open."""
    sc = action_scope(policy, assessed, within)
    a = pd.array(np.asarray(flagged, bool) & np.asarray(assessed, bool), dtype="boolean")
    a[sc != ACTION_SCOPES[0]] = pd.NA
    return a, sc
