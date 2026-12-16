from dataclasses import FrozenInstanceError

import pytest

from engine.analysis import AnalysisResult
from engine.core.schemas import AuditVerdict, EpistemicStatus, Quantity
from engine.models import ComponentModel, OperatingLimit
from engine.solvers import SolverResult
from engine.validation import (
    ValidationResult,
    validate_analysis_result,
    validate_component_model,
    validate_design,
    validate_models,
    validate_quantity,
    validate_solver_results,
    validate_verdicts,
)


def _verdict(
    check_id: str = "check-1",
    status: EpistemicStatus = EpistemicStatus.COMPUTED,
) -> AuditVerdict:
    return AuditVerdict(
        check_id=check_id,
        target="R1",
        status=status,
        summary="Check completed.",
        provenance={"rule": "limit", "inputs": ("R1",)},
    )


def _solver(
    *,
    solver: str = "solver",
    status: EpistemicStatus = EpistemicStatus.COMPUTED,
    quantity: Quantity | None = Quantity(
        2.0, "W", tolerance_pct=10.0, uncertainty_abs=0.25
    ),
    limitations: tuple[str, ...] = (),
) -> SolverResult:
    return SolverResult(
        solver=solver,
        target="R1",
        status=status,
        quantity=quantity,
        summary="Calculation completed.",
        provenance=(("input", "source"),),
        limitations=limitations,
    )


def _analysis(
    status: EpistemicStatus = EpistemicStatus.COMPUTED,
    reasons: tuple[str, ...] = (),
) -> AnalysisResult:
    return AnalysisResult(
        target="design",
        status=status,
        summary="Analysis completed.",
        reasons=reasons,
        provenance=(),
    )


def test_quantity_validation_keeps_tolerance_and_uncertainty_separate() -> None:
    valid = validate_quantity(
        Quantity(10.0, "V", tolerance_pct=5.0, uncertainty_abs=0.2)
    )
    missing = validate_quantity(Quantity(10.0, "V", tolerance_pct=5.0))

    assert valid.status is EpistemicStatus.COMPUTED
    assert missing.status is EpistemicStatus.NOT_MODELED
    assert any("uncertainty_abs" in reason for reason in missing.reasons)
    assert not any("tolerance_pct" in reason for reason in valid.reasons)


def test_zero_boundary_quantity_is_valid_and_repeatable() -> None:
    quantity = Quantity(0.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0)

    first = validate_quantity(quantity)
    repeated = validate_quantity(quantity)

    assert first.status is EpistemicStatus.COMPUTED
    assert first == repeated
    assert first.validation_id == repeated.validation_id


@pytest.mark.parametrize(
    ("quantity", "reason"),
    (
        (Quantity(float("nan"), "V", 0.0, 0.0), "nominal value must be finite"),
        (Quantity(float("inf"), "V", 0.0, 0.0), "nominal value must be finite"),
        (Quantity(float("-inf"), "V", 0.0, 0.0), "nominal value must be finite"),
        (Quantity(1.0, "V", float("nan"), 0.0), "tolerance_pct must be finite"),
        (Quantity(1.0, "V", float("inf"), 0.0), "tolerance_pct must be finite"),
        (Quantity(1.0, "V", 0.0, float("-inf")), "uncertainty_abs must be finite"),
        (Quantity(1.0, "V", -0.1, 0.0), "tolerance_pct must be finite"),
        (Quantity(1.0, "V", 0.0, -0.1), "uncertainty_abs must be finite"),
        (Quantity(1.0, "  ", 0.0, 0.0), "unit must not be empty"),
    ),
)
def test_invalid_quantity_values_are_rejected_deterministically(
    quantity: Quantity,
    reason: str,
) -> None:
    first = validate_quantity(quantity)
    repeated = validate_quantity(quantity)

    assert first.status is EpistemicStatus.NOT_MODELED
    assert any(reason in item for item in first.reasons)
    assert first == repeated
    assert first.validation_id == repeated.validation_id


@pytest.mark.parametrize(
    ("quantity", "reason"),
    (
        (None, "is missing"),
        (Quantity(1.0, "V"), "tolerance_pct"),
        (Quantity(1.0, "V", tolerance_pct=0.0), "uncertainty_abs"),
    ),
)
def test_missing_quantity_fields_are_reported(
    quantity: Quantity | None,
    reason: str,
) -> None:
    result = validate_quantity(quantity)

    assert result.status is EpistemicStatus.NOT_MODELED
    assert any(reason in item for item in result.reasons)


def test_operating_limit_rejects_incompatible_bound_units() -> None:
    with pytest.raises(ValueError, match="same unit"):
        OperatingLimit(
            "supply",
            minimum=Quantity(1.0, "V"),
            maximum=Quantity(5.0, "A"),
            status=EpistemicStatus.COMPUTED,
        )


def test_verdict_solver_and_analysis_validation_outcomes() -> None:
    assert validate_verdicts((_verdict(),)).status is EpistemicStatus.COMPUTED
    assert validate_verdicts(
        (_verdict(status=EpistemicStatus.NOT_MODELED),)
    ).status is EpistemicStatus.NOT_MODELED
    assert validate_solver_results((_solver(),)).status is EpistemicStatus.COMPUTED
    assert validate_solver_results(
        (_solver(limitations=("thermal drift is not modeled",)),)
    ).status is EpistemicStatus.NOT_MODELED
    assert validate_analysis_result(_analysis()).status is EpistemicStatus.COMPUTED
    assert validate_analysis_result(
        _analysis(EpistemicStatus.NOT_MODELED, ("missing solver output",))
    ).status is EpistemicStatus.NOT_MODELED


def test_model_validation_reports_default_unmodeled_physics() -> None:
    result = validate_component_model(ComponentModel(ref_des="U1"))

    assert result.status is EpistemicStatus.NOT_MODELED
    assert any("physical effect" in reason for reason in result.reasons)
    assert any("Datasheet ratings" in reason for reason in result.reasons)


def test_collection_validation_is_order_independent_and_immutable() -> None:
    models = (ComponentModel(ref_des="U1"), ComponentModel(ref_des="U2"))
    first = validate_models(models)
    reordered = validate_models(tuple(reversed(models)))

    assert first == reordered
    assert first.validation_id == reordered.validation_id
    assert first.provenance == tuple(sorted(first.provenance))
    assert isinstance(first, ValidationResult)
    with pytest.raises(FrozenInstanceError):
        first.status = EpistemicStatus.COMPUTED  # type: ignore[misc]


def test_design_validation_propagates_missing_inputs_and_is_deterministic() -> None:
    models = (ComponentModel(ref_des="U1"), ComponentModel(ref_des="U2"))
    verdicts = (_verdict(), _verdict("check-2"))
    solvers = (_solver(), _solver(solver="other"))
    analysis = _analysis()

    first = validate_design(models, verdicts, solvers, analysis)
    reordered = validate_design(
        tuple(reversed(models)),
        tuple(reversed(verdicts)),
        tuple(reversed(solvers)),
        analysis,
    )
    missing = validate_design((), (), (), _analysis())

    assert first == reordered
    assert first.validation_id == reordered.validation_id
    assert first.status is EpistemicStatus.NOT_MODELED
    assert missing.status is EpistemicStatus.NOT_MODELED
    assert any("No component models" in reason for reason in missing.reasons)
    assert any("No verification verdicts" in reason for reason in missing.reasons)
    assert any("No solver outputs" in reason for reason in missing.reasons)
