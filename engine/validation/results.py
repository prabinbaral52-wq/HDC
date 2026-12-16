from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from engine.analysis import AnalysisResult
from engine.core.schemas import (
    AuditVerdict,
    EpistemicStatus,
    Quantity,
    canonical_sha256,
)
from engine.models import ComponentModel
from engine.solvers import SolverResult

Provenance = tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class ValidationResult:
    """Immutable, deterministic outcome of validating modeled engine data."""

    target: str
    status: EpistemicStatus
    summary: str
    reasons: tuple[str, ...]
    provenance: Provenance
    validation_id: str = field(init=False)

    def __post_init__(self) -> None:
        reasons = tuple(sorted(set(self.reasons)))
        provenance = tuple(
            (name, tuple(sorted(identifiers)))
            for name, identifiers in sorted(self.provenance)
        )
        object.__setattr__(self, "reasons", reasons)
        object.__setattr__(self, "provenance", provenance)
        object.__setattr__(
            self,
            "validation_id",
            f"validation:{canonical_sha256(_validation_payload(self, reasons, provenance))}",
        )

    @property
    def audit_verdict(self) -> AuditVerdict:
        """Return a detached schema verdict for consumers of audit records."""
        return AuditVerdict(
            check_id=self.validation_id,
            target=self.target,
            status=self.status,
            summary=self.summary,
            provenance={
                "provenance": self.provenance,
                "reasons": self.reasons,
                "validation_id": self.validation_id,
            },
        )


def validate_quantity(
    quantity: Quantity | None,
    *,
    target: str = "quantity",
) -> ValidationResult:
    """Validate nominal value, unit, manufacturing tolerance, and uncertainty."""
    reasons = _quantity_reasons(quantity, target)
    identifier = canonical_sha256(_quantity_payload(quantity))
    return _result(
        target,
        reasons,
        (("quantities", (identifier,)),),
    )


def validate_component_model(model: ComponentModel) -> ValidationResult:
    """Validate all explicitly declared values, ratings, limits, and effects."""
    reasons: list[str] = []
    if model.datasheet_status is EpistemicStatus.NOT_MODELED:
        reasons.append(f"Datasheet ratings are NOT_MODELED: {model.datasheet_reason}")

    for parameter in model.parameters:
        if parameter.status is EpistemicStatus.NOT_MODELED or parameter.quantity is None:
            reasons.append(
                f"Parameter {parameter.name!r} is NOT_MODELED: {parameter.reason}"
            )
        else:
            reasons.extend(
                _quantity_reasons(parameter.quantity, f"parameter {parameter.name!r}")
            )

    for rating in model.ratings:
        if rating.status is EpistemicStatus.NOT_MODELED or rating.quantity is None:
            reasons.append(f"Rating {rating.name!r} is NOT_MODELED: {rating.reason}")
        else:
            reasons.extend(
                _quantity_reasons(rating.quantity, f"rating {rating.name!r}")
            )

    for limit in model.operating_limits:
        if limit.status is EpistemicStatus.NOT_MODELED:
            reasons.append(
                f"Operating limit {limit.name!r} is NOT_MODELED: {limit.reason}"
            )
        for bound_name, bound in (
            ("minimum", limit.minimum),
            ("maximum", limit.maximum),
        ):
            if bound is not None:
                reasons.extend(
                    _bound_reasons(bound, f"operating limit {limit.name!r} {bound_name}")
                )

    for effect in model.unmodeled_effects:
        reasons.append(
            f"Unmodeled physical effect {effect.name!r}: {effect.reason}"
        )

    return _result(
        model.ref_des,
        reasons,
        (("component_models", (model.model_sha256,)),),
    )


def validate_models(
    models: tuple[ComponentModel, ...] | list[ComponentModel],
    *,
    target: str = "design",
) -> ValidationResult:
    """Validate a collection of component models independent of input order."""
    reasons: list[str] = []
    if not models:
        reasons.append("No component models were supplied.")
    for model in models:
        reasons.extend(
            f"{model.ref_des}: {reason}"
            for reason in validate_component_model(model).reasons
        )
    return _result(
        target,
        reasons,
        (("component_models", tuple(model.model_sha256 for model in models)),),
    )


def validate_verdicts(
    verdicts: tuple[AuditVerdict, ...] | list[AuditVerdict],
    *,
    target: str = "verification",
) -> ValidationResult:
    """Check that supplied verification outcomes are present and modeled."""
    reasons: list[str] = []
    if not verdicts:
        reasons.append("No verification verdicts were supplied.")
    for verdict in verdicts:
        if verdict.status is EpistemicStatus.NOT_MODELED:
            reasons.append(
                f"Verification {verdict.check_id} is NOT_MODELED: {verdict.summary}"
            )
    identifiers = tuple(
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
    return _result(target, reasons, (("verification_verdicts", identifiers),))


def validate_solver_results(
    results: tuple[SolverResult, ...] | list[SolverResult],
    *,
    target: str = "solver_outputs",
) -> ValidationResult:
    """Check supplied solver outputs and report unmodeled solver limitations."""
    reasons: list[str] = []
    if not results:
        reasons.append("No solver outputs were supplied.")
    for result in results:
        label = f"Solver output {result.solver} for {result.target}"
        if result.status is EpistemicStatus.NOT_MODELED:
            reasons.append(f"{label} is NOT_MODELED: {result.summary}")
        elif result.quantity is None:
            reasons.append(f"{label} has no quantity.")
        else:
            reasons.extend(_quantity_reasons(result.quantity, label))
        reasons.extend(
            f"{label} has an unmodeled physical limitation: {limitation}"
            for limitation in result.limitations
        )
    return _result(
        target,
        reasons,
        (("solver_results", tuple(result.result_sha256 for result in results)),),
    )


def validate_analysis_result(analysis: AnalysisResult) -> ValidationResult:
    """Validate analysis status and retain its reasons and provenance."""
    reasons = list(analysis.reasons)
    if analysis.status is EpistemicStatus.NOT_MODELED and not reasons:
        reasons.append(
            "Analysis is NOT_MODELED but does not provide explicit reasons."
        )
    return _result(
        analysis.target,
        reasons,
        (("analysis_results", (analysis.analysis_id,)),),
    )


def validate_design(
    models: tuple[ComponentModel, ...] | list[ComponentModel],
    verdicts: tuple[AuditVerdict, ...] | list[AuditVerdict],
    solver_results: tuple[SolverResult, ...] | list[SolverResult],
    analysis: AnalysisResult,
    *,
    target: str = "design",
) -> ValidationResult:
    """Validate the full modeled design pipeline without filling in missing data."""
    results = (
        validate_models(models, target=target),
        validate_verdicts(verdicts),
        validate_solver_results(solver_results),
        validate_analysis_result(analysis),
    )
    reasons = tuple(reason for result in results for reason in result.reasons)
    provenance = tuple(
        (name, identifiers)
        for result in results
        for name, identifiers in result.provenance
    )
    return _result(target, reasons, provenance)


def _quantity_reasons(quantity: Quantity | None, label: str) -> list[str]:
    if quantity is None:
        return [f"{label} is missing."]
    reasons: list[str] = []
    if not isfinite(quantity.nominal):
        reasons.append(f"{label} nominal value must be finite.")
    if not quantity.unit.strip():
        reasons.append(f"{label} unit must not be empty.")
    if quantity.tolerance_pct is None:
        reasons.append(f"{label} is missing manufacturing tolerance_pct.")
    elif not isfinite(quantity.tolerance_pct) or quantity.tolerance_pct < 0:
        reasons.append(
            f"{label} manufacturing tolerance_pct must be finite and non-negative."
        )
    if quantity.uncertainty_abs is None:
        reasons.append(f"{label} is missing measurement/model uncertainty_abs.")
    elif not isfinite(quantity.uncertainty_abs) or quantity.uncertainty_abs < 0:
        reasons.append(
            f"{label} measurement/model uncertainty_abs must be finite and non-negative."
        )
    return reasons


def _bound_reasons(quantity: Quantity, label: str) -> list[str]:
    reasons: list[str] = []
    if not isfinite(quantity.nominal):
        reasons.append(f"{label} nominal value must be finite.")
    if not quantity.unit.strip():
        reasons.append(f"{label} unit must not be empty.")
    return reasons


def _quantity_payload(quantity: Quantity | None) -> dict[str, object] | None:
    if quantity is None:
        return None
    return {
        "nominal": _finite_payload_value(quantity.nominal),
        "tolerance_pct": _finite_payload_value(quantity.tolerance_pct),
        "uncertainty_abs": _finite_payload_value(quantity.uncertainty_abs),
        "unit": quantity.unit,
    }


def _finite_payload_value(value: float | None) -> float | str | None:
    if value is not None and not isfinite(value):
        return str(value)
    return value


def _result(
    target: str,
    reasons: tuple[str, ...] | list[str],
    provenance: tuple[tuple[str, tuple[str, ...]], ...],
) -> ValidationResult:
    ordered_reasons = tuple(sorted(set(reasons)))
    if ordered_reasons:
        return ValidationResult(
            target=target,
            status=EpistemicStatus.NOT_MODELED,
            summary="Validation is incomplete because required inputs or effects are unmodeled.",
            reasons=ordered_reasons,
            provenance=provenance,
        )
    return ValidationResult(
        target=target,
        status=EpistemicStatus.COMPUTED,
        summary="Validation completed from sufficient modeled inputs.",
        reasons=(),
        provenance=provenance,
    )


def _validation_payload(
    result: ValidationResult,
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
