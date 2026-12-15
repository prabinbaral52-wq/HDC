from dataclasses import FrozenInstanceError

import pytest

from api import (
    CapacitorModel,
    CircuitSpec,
    ComponentParameter,
    ComponentRating,
    ComponentSpec,
    EpistemicStatus,
    Quantity,
    ResistorModel,
    solve_rc_time_constant,
    solve_resistor_power,
)


def _resistor(
    resistance: Quantity | None,
    ratings: tuple[ComponentRating, ...] = (),
) -> ResistorModel:
    status = (
        EpistemicStatus.COMPUTED
        if resistance is not None
        else EpistemicStatus.NOT_MODELED
    )
    return ResistorModel(
        ref_des="R1",
        parameters=(ComponentParameter("resistance", resistance, status),),
        ratings=ratings,
        datasheet_status=(
            EpistemicStatus.COMPUTED if ratings else EpistemicStatus.NOT_MODELED
        ),
    )


def test_api_specs_and_solver_ids_are_deterministic() -> None:
    resistor_spec = ComponentSpec.create(
        "R1",
        "resistor",
        ("2", "1"),
        parameters={"resistance": 1000},
    )
    capacitor_spec = ComponentSpec.create(
        "C1",
        "capacitor",
        ("B", "A"),
        parameters={"capacitance": 1e-6},
    )
    circuit = CircuitSpec("example", (resistor_spec, capacitor_spec))
    reordered_circuit = CircuitSpec(
        "example",
        (
            ComponentSpec.create(
                "C1",
                "capacitor",
                ("A", "B"),
                parameters={"capacitance": 1e-6},
            ),
            ComponentSpec.create(
                "R1",
                "resistor",
                ("1", "2"),
                parameters={"resistance": 1000},
            ),
        ),
    )

    resistance = Quantity(1000, "ohm", tolerance_pct=1, uncertainty_abs=2)
    capacitance = Quantity(1e-6, "F", tolerance_pct=10, uncertainty_abs=1e-8)
    first = solve_rc_time_constant(
        _resistor(resistance),
        CapacitorModel(
            ref_des="C1",
            parameters=(
                ComponentParameter("capacitance", capacitance, EpistemicStatus.COMPUTED),
            ),
        ),
    )
    repeated = solve_rc_time_constant(
        _resistor(resistance),
        CapacitorModel(
            ref_des="C1",
            parameters=(
                ComponentParameter("capacitance", capacitance, EpistemicStatus.COMPUTED),
            ),
        ),
    )

    assert circuit.input_sha256 == reordered_circuit.input_sha256
    assert first == repeated
    assert first.result_sha256 == repeated.result_sha256


def test_api_preserves_computed_and_not_modeled_statuses() -> None:
    modeled = solve_rc_time_constant(
        _resistor(Quantity(1000, "ohm", tolerance_pct=0, uncertainty_abs=0)),
        CapacitorModel(
            ref_des="C1",
            parameters=(
                ComponentParameter(
                    "capacitance",
                    Quantity(1e-6, "F", tolerance_pct=0, uncertainty_abs=0),
                    EpistemicStatus.COMPUTED,
                ),
            ),
        ),
    )
    unmodeled = solve_rc_time_constant(
        _resistor(None),
        CapacitorModel(
            ref_des="C1",
            parameters=(
                ComponentParameter(
                    "capacitance",
                    Quantity(1e-6, "F", tolerance_pct=0, uncertainty_abs=0),
                    EpistemicStatus.COMPUTED,
                ),
            ),
        ),
    )

    assert modeled.status is EpistemicStatus.COMPUTED
    assert unmodeled.status is EpistemicStatus.NOT_MODELED
    assert unmodeled.quantity is None


def test_api_models_are_immutable_and_keep_tolerance_separate() -> None:
    resistor = _resistor(
        Quantity(100, "ohm", tolerance_pct=10, uncertainty_abs=2),
        ratings=(
            ComponentRating(
                "power",
                Quantity(2, "W", tolerance_pct=0, uncertainty_abs=0),
                EpistemicStatus.PROVEN,
            ),
        ),
    )
    current = Quantity(0.1, "A", tolerance_pct=5, uncertainty_abs=0.01)

    with pytest.raises(FrozenInstanceError):
        resistor.ref_des = "R2"  # type: ignore[misc]

    result = solve_resistor_power(
        resistor,
        current,
        current_status=EpistemicStatus.COMPUTED,
    )

    assert result.status is EpistemicStatus.COMPUTED
    assert result.quantity is not None
    assert result.quantity.tolerance_pct == pytest.approx(21.275)
    assert result.quantity.uncertainty_abs == pytest.approx(0.2342)
    assert result.quantity.tolerance_pct != result.quantity.uncertainty_abs


def test_public_api_end_to_end_flow() -> None:
    import api
    from api import (
        ComponentModel,
        ComponentParameter,
        EpistemicStatus,
        OperatingLimit,
        Quantity,
        ResistorModel,
        build_evidence_bundle,
        solve_resistor_power,
        validate_models,
        validate_solver_results,
        validate_verdicts,
        verify_component_operating_limits,
    )

    resistor = ResistorModel(
        ref_des="R_API_1",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(100.0, "ohm", tolerance_pct=1.0, uncertainty_abs=0.5),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        datasheet_status=EpistemicStatus.COMPUTED,
    )
    comp = ComponentModel(
        ref_des="R_API_1",
        parameters=(
            ComponentParameter(
                "current_draw",
                Quantity(0.05, "A", tolerance_pct=1.0, uncertainty_abs=0.001),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "current_draw",
                maximum=Quantity(0.10, "A", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    model_val = validate_models((comp,))
    assert model_val.status is EpistemicStatus.NOT_MODELED

    verdicts = verify_component_operating_limits(comp)
    verdict_val = validate_verdicts(verdicts, target="R_API_1")
    assert verdict_val.status is EpistemicStatus.COMPUTED

    power_res = solve_resistor_power(
        resistor,
        Quantity(0.05, "A", tolerance_pct=1.0, uncertainty_abs=0.001),
        current_status=EpistemicStatus.COMPUTED,
    )
    solver_val = validate_solver_results((power_res,))
    assert solver_val.status is EpistemicStatus.NOT_MODELED

    bundle = build_evidence_bundle(
        models=(comp,),
        verdicts=verdicts,
        solver_results=(power_res,),
    )
    assert len(bundle.records) >= 3
    assert hasattr(api, "__all__")
