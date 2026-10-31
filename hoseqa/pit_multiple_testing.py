"""Multiple-testing threshold policies for the point-in-time QA tests (PR 2).

STATUS: the statistical choice is NOT approved (decision D4 in docs/PHASE3A1_PIT_QA_AUDIT_AND_PLAN.md is open;
alpha/250 was explicitly not approved). There is deliberately no default policy: every PIT test function requires
a policy object, and the chosen policy and its error-rate claim are written next to every decision.

A "test" is one assessed hypothesis (one session for the calendar test; one session x check for the batch test).
Tests are numbered 1, 2, ... in time order, using only tests performed so far, so every threshold is point in time.

Policies offered (none is a default):
  PerTestAlpha(alpha)                       threshold alpha for every test. Controls the per-test false-positive
                                            rate only; NO family-wise error control.
  FixedFamilyBonferroni(alpha, family_size) threshold alpha / family_size, family_size fixed in advance.
                                            Bonferroni bounds the family-wise error rate by alpha over AT MOST
                                            family_size tests; the claim is void once more tests are performed,
                                            and every test is labelled within_declared_family True/False.
  SeenSoFarBonferroni(alpha)                threshold alpha / k for the k-th test (the convention of the Phase 3A.1
                                            pit_artefact_days). Point in time, but NO family-wise error control: the
                                            thresholds sum to about alpha * ln(n), which exceeds alpha. Provided only
                                            for comparison with that legacy convention.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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
    fwer_claim = "none: controls the per-test false-positive rate only, no family-wise error control"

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
        return (f"Bonferroni: family-wise error <= {self.alpha} over at most {self.family_size} tests declared in advance; "
                "void for tests beyond the declared family (within_declared_family = False)")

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
                  "family-wise error is NOT controlled (legacy pit_artefact_days convention, for comparison only)")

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
