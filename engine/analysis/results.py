from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from engine.core.schemas import (
    AuditVerdict,
    EpistemicStatus,
    canonical_sha256,
)
from engine.models import ComponentModel
from engine.solvers import SolverResult

Provenance = tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class AnalysisResult:
    """Immutable, deterministic summary of verification and solver outcomes."""

    target: str
    status: EpistemicStatus
    summary: str
    reasons: tuple[str, ...]
    provenance: Provenance
    analysis_id: str = field(init=False)

    def __post_init__(self) -> None:
        reasons = tuple(sorted(self.reasons))
        provenance = tuple(
            (name, tuple(sorted(identifiers)))
            for name, identifiers in sorted(self.provenance)
        )
        object.__setattr__(self, "reasons", reasons)
        object.__setattr__(self, "provenance", provenance)
        object.__setattr__(
            self,
            "analysis_id",
            f"analysis:{canonical_sha256(_analysis_payload(self, reasons, provenance))}",
        )


def analyze_assessments(
    verdicts: tuple[AuditVerdict, ...] | list[AuditVerdict],
    solver_results: tuple[SolverResult, ...] | list[SolverResult],
    *,
    target: str = "design",
) -> AnalysisResult:
    """Aggregate supplied verdicts and solver outputs without inferring missing data."""
    reasons: list[str] = []
    _collect_assessment_reasons(verdicts, solver_results, reasons)
    provenance = _assessment_provenance(verdicts, solver_results)
    return _result(target, reasons, _has_violation(verdicts, solver_results), provenance)


def analyze_design(
    models: tuple[ComponentModel, ...] | list[ComponentModel],
    verdicts: tuple[AuditVerdict, ...] | list[AuditVerdict],
    solver_results: tuple[SolverResult, ...] | list[SolverResult],
    *,
    target: str = "design",
) -> AnalysisResult:
    """Aggregate models, checks, and calculations; unmodeled physics stays explicit."""
    reasons: list[str] = []
    _collect_assessment_reasons(verdicts, solver_results, reasons)
    if not models:
        reasons.append("No component models were supplied.")
    for model in models:
        for rating in model.ratings:
            if rating.status is EpistemicStatus.NOT_MODELED or rating.quantity is None:
                reasons.append(
                    f"{model.ref_des} rating {rating.name!r} is NOT_MODELED: "
                    f"{rating.reason}"
                )
        for effect in model.unmodeled_effects:
            reasons.append(
                f"{model.ref_des} physical effect {effect.name!r} is NOT_MODELED: "
                f"{effect.reason}"
            )

    provenance_values = dict(_assessment_provenance(verdicts, solver_results))
    provenance_values["component_models"] = tuple(
        model.model_sha256 for model in models
    )
    provenance = tuple(
        (name, identifiers)
        for name, identifiers in provenance_values.items()
    )
    return _result(
        target,
        reasons,
        _has_violation(verdicts, solver_results),
        provenance,
    )


def _collect_assessment_reasons(
    verdicts: tuple[AuditVerdict, ...] | list[AuditVerdict],
    solver_results: tuple[SolverResult, ...] | list[SolverResult],
    reasons: list[str],
) -> None:
    if not verdicts:
        reasons.append("No verification verdicts were supplied.")
    if not solver_results:
        reasons.append("No solver outputs were supplied.")
    for verdict in verdicts:
        if verdict.status is EpistemicStatus.NOT_MODELED:
            reasons.append(
                f"Verification {verdict.check_id} is NOT_MODELED: {verdict.summary}"
            )
    for result in solver_results:
        if result.status is EpistemicStatus.NOT_MODELED:
            reasons.append(
                f"Solver output {result.solver} for {result.target} is NOT_MODELED: "
                f"{result.summary}"
            )
            continue
        if result.quantity is None:
            reasons.append(
                f"Solver output {result.solver} for {result.target} has no quantity."
            )
            continue
        quantity = result.quantity
        if (
            quantity.tolerance_pct is None
            or quantity.uncertainty_abs is None
        ):
            missing = [
                name
                for name, value in (
                    ("tolerance_pct", quantity.tolerance_pct),
                    ("uncertainty_abs", quantity.uncertainty_abs),
                )
                if value is None
            ]
            reasons.append(
                f"Solver output {result.solver} for {result.target} is missing "
                + " and ".join(missing)
                + "."
            )
        elif (
            not isfinite(quantity.nominal)
            or not quantity.unit.strip()
            or not isfinite(quantity.tolerance_pct)
            or not isfinite(quantity.uncertainty_abs)
            or quantity.tolerance_pct < 0
            or quantity.uncertainty_abs < 0
        ):
            reasons.append(
                f"Solver output {result.solver} for {result.target} has invalid "
                "nominal, unit, tolerance_pct, or uncertainty_abs."
            )
        for limitation in result.limitations:
            reasons.append(
                f"Solver output {result.solver} for {result.target} has an "
                f"unmodeled physical limitation: {limitation}"
            )


def _assessment_provenance(
    verdicts: tuple[AuditVerdict, ...] | list[AuditVerdict],
    solver_results: tuple[SolverResult, ...] | list[SolverResult],
) -> Provenance:
    verdict_ids = tuple(
        canonical_sha256(
            {
                "check_id": verdict.check_id,
                "provenance": _sort_mapping(verdict.provenance),
                "status": verdict.status.value,
                "summary": verdict.summary,
                "target": verdict.target,
            }
        )
        for verdict in verdicts
    )
    return (
        ("solver_results", tuple(result.result_sha256 for result in solver_results)),
        ("verification_verdicts", verdict_ids),
    )


def _result(
    target: str,
    reasons: list[str],
    has_violation: bool,
    provenance: Provenance,
) -> AnalysisResult:
    if reasons:
        status = EpistemicStatus.NOT_MODELED
        summary = "Analysis is incomplete because required inputs or effects are unmodeled."
    elif has_violation:
        status = EpistemicStatus.VIOLATION
        summary = "Analysis contains a verification or solver violation."
    else:
        status = EpistemicStatus.COMPUTED
        summary = "Analysis completed from modeled verification and solver outputs."
    return AnalysisResult(
        target=target,
        status=status,
        summary=summary,
        reasons=tuple(reasons),
        provenance=provenance,
    )


def _has_violation(
    verdicts: tuple[AuditVerdict, ...] | list[AuditVerdict],
    solver_results: tuple[SolverResult, ...] | list[SolverResult],
) -> bool:
    return any(
        verdict.status is EpistemicStatus.VIOLATION for verdict in verdicts
    ) or any(result.status is EpistemicStatus.VIOLATION for result in solver_results)


def _analysis_payload(
    result: AnalysisResult,
    reasons: tuple[str, ...],
    provenance: Provenance,
) -> dict[str, object]:
    return {
        "provenance": provenance,
        "reasons": reasons,
        "status": result.status.value,
        "summary": result.summary,
        "target": result.target,
    }


def _sort_mapping(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sort_mapping(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return tuple(_sort_mapping(item) for item in value)
    return value
