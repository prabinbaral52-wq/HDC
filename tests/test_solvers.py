from dataclasses import FrozenInstanceError

import pytest

from engine.core.schemas import EpistemicStatus, Quantity
from engine.models import (
    CapacitorModel,
    ComponentParameter,
    ComponentRating,
    InductorModel,
    ResistorModel,
)
from engine.solvers import (
    SolverResult,
    solve_inductor_energy,
    solve_ohm_current,
    solve_ohm_resistance,
    solve_ohm_voltage,
    solve_parallel_resistance,
    solve_current_divider,
    solve_series_resistance,
    solve_voltage_divider,
    solve_rc_time_constant,
    solve_resistor_power,
)


def _resistor(
    *,
    ref_des: str = "R1",
    resistance: Quantity | None = None,
    ratings: tuple[ComponentRating, ...] = (),
) -> ResistorModel:
    parameter = ComponentParameter(
        "resistance",
        resistance,
        (
            EpistemicStatus.PROVEN
            if resistance is not None
            else EpistemicStatus.NOT_MODELED
        ),
    )
    return ResistorModel(
        ref_des=ref_des,
        parameters=(parameter,),
        ratings=ratings,
        datasheet_status=(
            EpistemicStatus.PROVEN if ratings else EpistemicStatus.NOT_MODELED
        ),
    )


def _power_rating() -> tuple[ComponentRating, ...]:
    return (
        ComponentRating(
            "voltage",
            Quantity(50, "V"),
            EpistemicStatus.PROVEN,
        ),
        ComponentRating(
            "power",
            Quantity(2, "W", tolerance_pct=0, uncertainty_abs=0),
            EpistemicStatus.PROVEN,
        ),
    )


def test_resistor_power_is_deterministic_and_preserves_distinct_ranges() -> None:
    resistor = _resistor(
        resistance=Quantity(100, "ohm", tolerance_pct=10, uncertainty_abs=2),
        ratings=_power_rating(),
    )
    current = Quantity(0.1, "A", tolerance_pct=5, uncertainty_abs=0.01)

    first = solve_resistor_power(resistor, current)
    reordered_resistor = _resistor(
        resistance=Quantity(100, "ohm", tolerance_pct=10, uncertainty_abs=2),
        ratings=tuple(reversed(_power_rating())),
    )
    reordered = solve_resistor_power(reordered_resistor, current)

    assert first == reordered
    assert first.status is EpistemicStatus.COMPUTED
    assert first.quantity is not None
    assert first.quantity.nominal == pytest.approx(1)
    assert first.quantity.unit == "W"
    assert first.quantity.tolerance_pct == pytest.approx(21.275)
    assert first.quantity.uncertainty_abs == pytest.approx(0.2342)
    assert first.result_sha256 == reordered.result_sha256
    assert first.limitations


def test_resistor_power_reports_missing_rating_and_invalid_inputs() -> None:
    missing_rating = solve_resistor_power(
        _resistor(resistance=Quantity(100, "ohm", tolerance_pct=0, uncertainty_abs=0)),
        Quantity(0.1, "A", tolerance_pct=0, uncertainty_abs=0),
    )
    missing_uncertainty = solve_resistor_power(
        _resistor(
            resistance=Quantity(100, "ohm", tolerance_pct=0, uncertainty_abs=0),
            ratings=_power_rating(),
        ),
        Quantity(0.1, "A", tolerance_pct=0),
    )

    assert missing_rating.status is EpistemicStatus.NOT_MODELED
    assert "power rating" in missing_rating.summary
    assert missing_uncertainty.status is EpistemicStatus.NOT_MODELED
    assert "uncertainty_abs" in missing_uncertainty.summary


def test_rc_time_constant_is_order_independent_and_reports_unmodeled_effects() -> None:
    resistor = _resistor(
        resistance=Quantity(1000, "ohm", tolerance_pct=1, uncertainty_abs=2)
    )
    capacitor = CapacitorModel(
        ref_des="C1",
        parameters=(
            ComponentParameter(
                "esr",
                Quantity(0.1, "ohm", tolerance_pct=5, uncertainty_abs=0.01),
                EpistemicStatus.PROVEN,
            ),
            ComponentParameter(
                "capacitance",
                Quantity(1e-6, "F", tolerance_pct=10, uncertainty_abs=1e-8),
                EpistemicStatus.PROVEN,
            ),
        ),
    )
    result = solve_rc_time_constant(resistor, capacitor)
    reordered_capacitor = CapacitorModel(
        ref_des="C1",
        parameters=tuple(reversed(capacitor.parameters)),
    )
    reordered_result = solve_rc_time_constant(resistor, reordered_capacitor)

    assert result == reordered_result
    assert result.status is EpistemicStatus.COMPUTED
    assert result.quantity is not None
    assert result.quantity.nominal == pytest.approx(0.001)
    assert result.quantity.tolerance_pct == pytest.approx(11.1)
    assert result.quantity.uncertainty_abs == pytest.approx(1.202e-5)
    assert any("unmodeled_physics" in item for item in result.limitations)


def test_inductor_energy_and_not_modeled_parameter() -> None:
    inductor = InductorModel(
        ref_des="L1",
        parameters=(
            ComponentParameter(
                "inductance",
                Quantity(0.01, "H", tolerance_pct=10, uncertainty_abs=0.001),
                EpistemicStatus.PROVEN,
            ),
        ),
    )
    result = solve_inductor_energy(
        inductor,
        Quantity(2, "A", tolerance_pct=5, uncertainty_abs=0.1),
    )
    missing = solve_inductor_energy(
        InductorModel(ref_des="L2"),
        Quantity(2, "A", tolerance_pct=5, uncertainty_abs=0.1),
    )

    assert result.status is EpistemicStatus.COMPUTED
    assert result.quantity is not None
    assert result.quantity.nominal == pytest.approx(0.02)
    assert missing.status is EpistemicStatus.NOT_MODELED
    assert "inductance" in missing.summary


def test_solver_result_is_immutable_and_audit_verdict_is_detached() -> None:
    result = solve_resistor_power(
        _resistor(
            resistance=Quantity(100, "ohm", tolerance_pct=0, uncertainty_abs=0),
            ratings=_power_rating(),
        ),
        Quantity(0.1, "A", tolerance_pct=0, uncertainty_abs=0),
    )
    verdict = result.audit_verdict
    verdict.provenance["result_sha256"] = "changed"

    assert isinstance(result, SolverResult)
    assert result.audit_verdict.provenance["result_sha256"] == result.result_sha256
    with pytest.raises(FrozenInstanceError):
        result.status = EpistemicStatus.NOT_MODELED  # type: ignore[misc]


def test_ohm_current_computes_nominal_and_rejects_nonpositive_resistance_range() -> None:
    resistor = _resistor(
        resistance=Quantity(1000, "ohm", tolerance_pct=5, uncertainty_abs=10),
    )
    voltage = Quantity(5.0, "V", tolerance_pct=1, uncertainty_abs=0.05)

    res = solve_ohm_current(resistor, voltage)
    assert res.status is EpistemicStatus.COMPUTED
    assert res.quantity is not None
    assert res.quantity.unit == "A"
    assert res.quantity.nominal == pytest.approx(0.005)

    wide_unc_resistor = _resistor(
        resistance=Quantity(100, "ohm", tolerance_pct=0, uncertainty_abs=150),
    )
    bad = solve_ohm_current(wide_unc_resistor, Quantity(5.0, "V", tolerance_pct=0, uncertainty_abs=0.1))
    assert bad.status is EpistemicStatus.NOT_MODELED


def test_ohm_voltage_computes_nominal() -> None:
    resistor = _resistor(
        resistance=Quantity(1000, "ohm", tolerance_pct=5, uncertainty_abs=10),
    )
    current = Quantity(0.005, "A", tolerance_pct=1, uncertainty_abs=0.0001)

    res = solve_ohm_voltage(resistor, current)
    assert res.status is EpistemicStatus.COMPUTED
    assert res.quantity is not None
    assert res.quantity.unit == "V"
    assert res.quantity.nominal == pytest.approx(5.0)


def test_ohm_resistance_computes_nominal_and_rejects_nonpositive_current_range() -> None:
    voltage = Quantity(5.0, "V", tolerance_pct=1, uncertainty_abs=0.05)
    current = Quantity(0.005, "A", tolerance_pct=2, uncertainty_abs=0.0001)

    res = solve_ohm_resistance(voltage, current)
    assert res.status is EpistemicStatus.COMPUTED
    assert res.quantity is not None
    assert res.quantity.unit == "ohm"
    assert res.quantity.nominal == pytest.approx(1000.0)

    wide_unc_current = Quantity(0.005, "A", tolerance_pct=0, uncertainty_abs=0.01)
    bad = solve_ohm_resistance(voltage, wide_unc_current)
    assert bad.status is EpistemicStatus.NOT_MODELED


def test_series_resistance_computes_sum_and_rejects_empty() -> None:
    r1 = _resistor(
        ref_des="R1",
        resistance=Quantity(100, "ohm", tolerance_pct=5, uncertainty_abs=1),
    )
    r2 = _resistor(
        ref_des="R2",
        resistance=Quantity(200, "ohm", tolerance_pct=5, uncertainty_abs=2),
    )

    res = solve_series_resistance((r1, r2))
    assert res.status is EpistemicStatus.COMPUTED
    assert res.quantity is not None
    assert res.quantity.unit == "ohm"
    assert res.quantity.nominal == pytest.approx(300.0)

    empty = solve_series_resistance(())
    assert empty.status is EpistemicStatus.NOT_MODELED


def test_parallel_resistance_computes_equivalent_and_rejects_nonpositive_bounds() -> None:
    r1 = _resistor(
        ref_des="R1",
        resistance=Quantity(100, "ohm", tolerance_pct=5, uncertainty_abs=1),
    )
    r2 = _resistor(
        ref_des="R2",
        resistance=Quantity(100, "ohm", tolerance_pct=5, uncertainty_abs=1),
    )

    res = solve_parallel_resistance((r1, r2))
    assert res.status is EpistemicStatus.COMPUTED
    assert res.quantity is not None
    assert res.quantity.unit == "ohm"
    assert res.quantity.nominal == pytest.approx(50.0)

    wide_unc = _resistor(
        ref_des="R_bad",
        resistance=Quantity(10, "ohm", tolerance_pct=0, uncertainty_abs=20),
    )
    bad = solve_parallel_resistance((r1, wide_unc))
    assert bad.status is EpistemicStatus.NOT_MODELED


def test_voltage_divider_computes_nominal_and_rejects_invalid_inputs() -> None:
    vin = Quantity(10.0, "V", tolerance_pct=2, uncertainty_abs=0.1)
    r_top = _resistor(
        ref_des="R1",
        resistance=Quantity(300.0, "ohm", tolerance_pct=1, uncertainty_abs=1.0),
    )
    r_bot = _resistor(
        ref_des="R2",
        resistance=Quantity(700.0, "ohm", tolerance_pct=1, uncertainty_abs=1.0),
    )

    res1 = solve_voltage_divider(vin, r_top, r_bot)
    res2 = solve_voltage_divider(vin, r_top, r_bot)
    assert res1.status is EpistemicStatus.COMPUTED
    assert res1.quantity is not None
    assert res1.quantity.unit == "V"
    assert res1.quantity.nominal == pytest.approx(7.0)
    assert res1.result_sha256 == res2.result_sha256

    unmodeled_bot = _resistor(ref_des="R2_OPEN")
    assert solve_voltage_divider(vin, r_top, unmodeled_bot).status is EpistemicStatus.NOT_MODELED

    wide_unc_bot = _resistor(
        ref_des="R2_BAD",
        resistance=Quantity(10.0, "ohm", tolerance_pct=0, uncertainty_abs=20.0),
    )
    assert solve_voltage_divider(vin, r_top, wide_unc_bot).status is EpistemicStatus.NOT_MODELED


def test_current_divider_computes_branch_current_and_rejects_invalid_inputs() -> None:
    itot = Quantity(1.2, "A", tolerance_pct=2, uncertainty_abs=0.01)
    r_branch = _resistor(
        ref_des="R1",
        resistance=Quantity(100.0, "ohm", tolerance_pct=1, uncertainty_abs=0.5),
    )
    r_other = _resistor(
        ref_des="R2",
        resistance=Quantity(300.0, "ohm", tolerance_pct=1, uncertainty_abs=0.5),
    )

    res1 = solve_current_divider(itot, r_branch, r_other)
    res2 = solve_current_divider(itot, r_branch, r_other)
    assert res1.status is EpistemicStatus.COMPUTED
    assert res1.quantity is not None
    assert res1.quantity.unit == "A"
    assert res1.quantity.nominal == pytest.approx(0.9)
    assert res1.result_sha256 == res2.result_sha256

    unmodeled_branch = _resistor(ref_des="R1_OPEN")
    assert solve_current_divider(itot, unmodeled_branch, r_other).status is EpistemicStatus.NOT_MODELED

    wide_unc_branch = _resistor(
        ref_des="R1_BAD",
        resistance=Quantity(5.0, "ohm", tolerance_pct=0, uncertainty_abs=10.0),
    )
    assert solve_current_divider(itot, wide_unc_branch, r_other).status is EpistemicStatus.NOT_MODELED


def test_dividers_flow_into_validation_and_evidence_bundle() -> None:
    from engine.evidence.records import build_evidence_bundle
    from engine.validation.results import validate_solver_results

    vin = Quantity(12.0, "V", tolerance_pct=1.0, uncertainty_abs=0.05)
    r_top = _resistor(
        ref_des="R_TOP",
        resistance=Quantity(200.0, "ohm", tolerance_pct=1.0, uncertainty_abs=0.5),
    )
    r_bot = _resistor(
        ref_des="R_BOT",
        resistance=Quantity(200.0, "ohm", tolerance_pct=1.0, uncertainty_abs=0.5),
    )
    v_div = solve_voltage_divider(vin, r_top, r_bot, ref_des="DIV_1")
    i_div = solve_current_divider(
        Quantity(0.06, "A", tolerance_pct=1.0, uncertainty_abs=0.001),
        r_top,
        r_bot,
        ref_des="IDIV_1",
    )

    val = validate_solver_results((v_div, i_div))
    assert val.status is EpistemicStatus.NOT_MODELED

    bundle = build_evidence_bundle(solver_results=(v_div, i_div))
    assert len(bundle.records) == 2
    assert {rec.status for rec in bundle.records} == {EpistemicStatus.COMPUTED}
    assert v_div.audit_verdict.check_id == f"voltage-divider:{v_div.result_sha256}"


def test_solver_unit_mismatches_and_zero_or_negative_boundaries() -> None:
    wrong_unit_current = solve_ohm_current(
        _resistor(resistance=Quantity(100, "ohm", tolerance_pct=1, uncertainty_abs=1)),
        Quantity(5.0, "A", tolerance_pct=1, uncertainty_abs=0.05),
    )
    assert wrong_unit_current.status is EpistemicStatus.NOT_MODELED
    assert "unit" in wrong_unit_current.summary.lower()

    zero_nominal_voltage = solve_ohm_current(
        _resistor(resistance=Quantity(100, "ohm", tolerance_pct=1, uncertainty_abs=1)),
        Quantity(0.0, "V", tolerance_pct=5, uncertainty_abs=0.01),
    )
    assert zero_nominal_voltage.status is EpistemicStatus.COMPUTED
    assert zero_nominal_voltage.quantity is not None
    assert zero_nominal_voltage.quantity.nominal == pytest.approx(0.0)

    missing_inductor_unc = solve_inductor_energy(
        InductorModel(
            ref_des="L1",
            parameters=(
                ComponentParameter(
                    "inductance",
                    Quantity(0.01, "H", tolerance_pct=5, uncertainty_abs=0.001),
                    EpistemicStatus.PROVEN,
                ),
            ),
        ),
        Quantity(2.0, "A", tolerance_pct=5),
    )
    assert missing_inductor_unc.status is EpistemicStatus.NOT_MODELED
    assert "uncertainty_abs" in missing_inductor_unc.summary


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field", ["nominal", "tolerance_pct", "uncertainty_abs"])
def test_ohm_current_rejects_nonfinite_quantity_fields(
    bad_value: float,
    field: str,
) -> None:
    values = {
        "nominal": 5.0,
        "tolerance_pct": 0.0,
        "uncertainty_abs": 0.0,
    }
    values[field] = bad_value
    result = solve_ohm_current(
        _resistor(resistance=Quantity(100, "ohm", tolerance_pct=0, uncertainty_abs=0)),
        Quantity(**values, unit="V"),
    )

    assert result.status is EpistemicStatus.NOT_MODELED
    assert "finite" in result.summary.lower()


def test_solver_zero_and_exact_rating_boundaries() -> None:
    resistor = _resistor(
        resistance=Quantity(2, "ohm", tolerance_pct=0, uncertainty_abs=0),
        ratings=_power_rating(),
    )
    at_power_limit = solve_resistor_power(
        resistor,
        Quantity(1, "A", tolerance_pct=0, uncertainty_abs=0),
    )
    zero_voltage_with_uncertainty = solve_ohm_current(
        _resistor(resistance=Quantity(100, "ohm", tolerance_pct=0, uncertainty_abs=0)),
        Quantity(0, "V", tolerance_pct=0, uncertainty_abs=0.1),
    )
    zero_current_voltage = solve_ohm_voltage(
        _resistor(resistance=Quantity(100, "ohm", tolerance_pct=0, uncertainty_abs=0)),
        Quantity(0, "A", tolerance_pct=0, uncertainty_abs=0),
    )
    zero_current_resistance = solve_ohm_resistance(
        Quantity(5, "V", tolerance_pct=0, uncertainty_abs=0),
        Quantity(0, "A", tolerance_pct=0, uncertainty_abs=0),
    )

    assert at_power_limit.status is EpistemicStatus.COMPUTED
    assert at_power_limit.quantity is not None
    assert at_power_limit.quantity.nominal == pytest.approx(2)
    assert zero_voltage_with_uncertainty.status is EpistemicStatus.COMPUTED
    assert zero_voltage_with_uncertainty.quantity is not None
    assert zero_voltage_with_uncertainty.quantity.nominal == 0
    assert zero_voltage_with_uncertainty.quantity.uncertainty_abs == pytest.approx(0.001)
    assert zero_current_voltage.status is EpistemicStatus.COMPUTED
    assert zero_current_voltage.quantity is not None
    assert zero_current_voltage.quantity.nominal == 0
    assert zero_current_resistance.status is EpistemicStatus.NOT_MODELED


def test_solver_rejects_extreme_intermediate_overflow_deterministically() -> None:
    large_current = Quantity(1e308, "A", tolerance_pct=0, uncertainty_abs=0)
    inductor = InductorModel(
        ref_des="L1",
        parameters=(
            ComponentParameter(
                "inductance",
                Quantity(1, "H", tolerance_pct=0, uncertainty_abs=0),
                EpistemicStatus.PROVEN,
            ),
        ),
    )
    power = solve_resistor_power(
        _resistor(
            resistance=Quantity(1, "ohm", tolerance_pct=0, uncertainty_abs=0),
            ratings=_power_rating(),
        ),
        large_current,
    )
    energy = solve_inductor_energy(inductor, large_current)
    tiny_parallel = solve_parallel_resistance(
        (
            _resistor(
                resistance=Quantity(5e-324, "ohm", tolerance_pct=0, uncertainty_abs=0)
            ),
        )
    )
    huge_top = _resistor(
        resistance=Quantity(1e308, "ohm", tolerance_pct=0, uncertainty_abs=0)
    )
    huge_bottom = _resistor(
        resistance=Quantity(1e308, "ohm", tolerance_pct=0, uncertainty_abs=0)
    )
    voltage_divider = solve_voltage_divider(
        Quantity(5, "V", tolerance_pct=0, uncertainty_abs=0),
        huge_top,
        huge_bottom,
    )
    current_divider = solve_current_divider(
        Quantity(1, "A", tolerance_pct=0, uncertainty_abs=0),
        huge_top,
        huge_bottom,
    )

    for result in (power, energy, tiny_parallel, voltage_divider, current_divider):
        assert result.status is EpistemicStatus.NOT_MODELED
        assert result.quantity is None


def test_zero_lower_resistance_bound_is_valid_in_series_but_not_parallel() -> None:
    resistor = _resistor(
        resistance=Quantity(100, "ohm", tolerance_pct=100, uncertainty_abs=100)
    )

    series = solve_series_resistance((resistor,))
    parallel = solve_parallel_resistance((resistor,))

    assert series.status is EpistemicStatus.COMPUTED
    assert series.quantity is not None
    assert series.quantity.nominal == pytest.approx(100)
    assert parallel.status is EpistemicStatus.NOT_MODELED


def test_solver_results_are_repeatable_for_boundary_inputs() -> None:
    resistor = _resistor(
        resistance=Quantity(100, "ohm", tolerance_pct=0, uncertainty_abs=0)
    )
    voltage = Quantity(0, "V", tolerance_pct=0, uncertainty_abs=0)

    first = solve_ohm_current(resistor, voltage)
    second = solve_ohm_current(resistor, voltage)

    assert first == second
    assert first.result_sha256 == second.result_sha256
