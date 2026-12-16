from dataclasses import FrozenInstanceError

import pytest

from engine.analysis import AnalysisResult, analyze_assessments, analyze_design
from engine.core.schemas import AuditVerdict, EpistemicStatus, Quantity
from engine.models import ComponentModel, ComponentParameter, ResistorModel
from engine.solvers import SolverResult, solve_resistor_power


def _verdict(
    *,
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


def _solver_result(
    *,
    solver: str = "solver",
    quantity: Quantity | None = Quantity(
        2.0, "W", tolerance_pct=10.0, uncertainty_abs=0.25
    ),
    status: EpistemicStatus = EpistemicStatus.COMPUTED,
    limitations: tuple[str, ...] = (),
) -> SolverResult:
    return SolverResult(
        solver=solver,
        target="R1",
        status=status,
        quantity=quantity,
        summary="Calculation completed.",
        provenance=(("input", "abc"),),
        limitations=limitations,
    )


def test_assessment_is_deterministic_and_independent_of_collection_order() -> None:
    verdicts = (_verdict(), _verdict(check_id="check-2"))
    outputs = (_solver_result(), _solver_result(solver="other"))

    result = analyze_assessments(verdicts, outputs)
    reordered = analyze_assessments(tuple(reversed(verdicts)), tuple(reversed(outputs)))

    assert result == reordered
    assert result.analysis_id == reordered.analysis_id
    assert result.status is EpistemicStatus.COMPUTED
    assert result.provenance == tuple(sorted(result.provenance))


def test_missing_assessments_and_unmodeled_solver_output_are_not_modeled() -> None:
    missing = analyze_assessments((), ())
    unmodeled = analyze_assessments(
        (_verdict(),),
        (
            _solver_result(
                quantity=None,
                status=EpistemicStatus.NOT_MODELED,
            ),
        ),
    )

    assert missing.status is EpistemicStatus.NOT_MODELED
    assert any("No verification verdicts" in reason for reason in missing.reasons)
    assert any("No solver outputs" in reason for reason in missing.reasons)
    assert unmodeled.status is EpistemicStatus.NOT_MODELED
    assert any("NOT_MODELED" in reason for reason in unmodeled.reasons)


def test_missing_uncertainty_or_solver_limitation_is_not_modeled() -> None:
    missing_uncertainty = analyze_assessments(
        (_verdict(),),
        (_solver_result(quantity=Quantity(2.0, "W", tolerance_pct=1.0)),),
    )
    limited = analyze_assessments(
        (_verdict(),),
        (_solver_result(limitations=("temperature drift is not modeled",)),),
    )

    assert missing_uncertainty.status is EpistemicStatus.NOT_MODELED
    assert any("uncertainty_abs" in reason for reason in missing_uncertainty.reasons)
    assert limited.status is EpistemicStatus.NOT_MODELED
    assert any("temperature drift" in reason for reason in limited.reasons)


def test_zero_boundary_values_are_valid_and_analysis_is_repeatable() -> None:
    solver = _solver_result(
        quantity=Quantity(0.0, "W", tolerance_pct=0.0, uncertainty_abs=0.0)
    )

    first = analyze_assessments((_verdict(),), (solver,))
    repeated = analyze_assessments((_verdict(),), (solver,))

    assert first.status is EpistemicStatus.COMPUTED
    assert first == repeated
    assert first.analysis_id == repeated.analysis_id


@pytest.mark.parametrize(
    ("quantity", "reason"),
    (
        (None, "has no quantity"),
        (Quantity(1.0, "", tolerance_pct=0.0, uncertainty_abs=0.0), "invalid"),
        (Quantity(1.0, "W", tolerance_pct=-1.0, uncertainty_abs=0.0), "invalid"),
        (Quantity(1.0, "W", tolerance_pct=0.0, uncertainty_abs=-1.0), "invalid"),
        (Quantity(1.0, "W", tolerance_pct=None, uncertainty_abs=0.0), "tolerance_pct"),
        (Quantity(1.0, "W", tolerance_pct=0.0), "uncertainty_abs"),
    ),
)
def test_invalid_or_missing_solver_fields_are_not_modeled(
    quantity: Quantity | None,
    reason: str,
) -> None:
    result = analyze_assessments(
        (_verdict(),),
        (_solver_result(quantity=quantity),),
    )

    assert result.status is EpistemicStatus.NOT_MODELED
    assert any(reason in item for item in result.reasons)


def test_design_marks_missing_ratings_and_physical_effects() -> None:
    result = solve_resistor_power(
        ResistorModel(
            ref_des="R1",
            parameters=(
                ComponentParameter(
                    "resistance",
                    Quantity(100, "ohm", tolerance_pct=5, uncertainty_abs=1),
                    EpistemicStatus.COMPUTED,
                ),
            ),
        ),
        Quantity(0.1, "A", tolerance_pct=2, uncertainty_abs=0.01),
    )
    design = analyze_design(
        (ComponentModel(ref_des="U1"),),
        (_verdict(),),
        (result,),
    )

    assert design.status is EpistemicStatus.NOT_MODELED
    assert any("power rating" in reason for reason in design.reasons)
    assert any("physical effect" in reason for reason in design.reasons)


def test_design_provenance_is_independent_of_model_order() -> None:
    models = (ComponentModel(ref_des="U1"), ComponentModel(ref_des="U2"))
    verdicts = (_verdict(),)
    outputs = (_solver_result(),)

    first = analyze_design(models, verdicts, outputs)
    reordered = analyze_design(tuple(reversed(models)), verdicts, outputs)

    assert first == reordered
    assert first.analysis_id == reordered.analysis_id


def test_analysis_result_is_immutable_and_separates_tolerance_from_uncertainty() -> None:
    result = _solver_result()
    analysis = analyze_assessments((_verdict(),), (result,))

    assert result.quantity is not None
    assert result.quantity.tolerance_pct == pytest.approx(10.0)
    assert result.quantity.uncertainty_abs == pytest.approx(0.25)
    with pytest.raises(FrozenInstanceError):
        analysis.status = EpistemicStatus.NOT_MODELED  # type: ignore[misc]
    assert isinstance(analysis, AnalysisResult)


def test_design_with_both_violation_and_unmodeled_effects_reports_not_modeled() -> None:
    models = (ComponentModel(ref_des="R1"),)
    violation_verdict = _verdict(check_id="over-limit", status=EpistemicStatus.VIOLATION)
    outputs = (_solver_result(),)

    result = analyze_design(models, (violation_verdict,), outputs)

    assert result.status is EpistemicStatus.NOT_MODELED
    assert any("R1 physical effect 'unmodeled_physics'" in reason for reason in result.reasons)
