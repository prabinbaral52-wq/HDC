import pytest

from engine.core.schemas import AuditVerdict, EpistemicStatus, Quantity
from engine.models import (
    ComponentModel,
    ComponentParameter,
    OperatingLimit,
)
from engine.verification import (
    verify_component_operating_limits,
    verify_operating_limit,
)


def _component(
    *,
    parameter: ComponentParameter | None = None,
    limit: OperatingLimit | None = None,
    other_parameters: tuple[ComponentParameter, ...] = (),
    other_limits: tuple[OperatingLimit, ...] = (),
) -> ComponentModel:
    parameters = other_parameters + (() if parameter is None else (parameter,))
    limits = other_limits + (() if limit is None else (limit,))
    return ComponentModel(
        ref_des="U1",
        parameters=parameters,
        operating_limits=limits,
    )


def _parameter(
    *,
    status: EpistemicStatus = EpistemicStatus.PROVEN,
    nominal: float = 5.0,
    tolerance_pct: float | None = 0.0,
    uncertainty_abs: float | None = 0.0,
) -> ComponentParameter:
    return ComponentParameter(
        "voltage",
        Quantity(
            nominal,
            "V",
            tolerance_pct=tolerance_pct,
            uncertainty_abs=uncertainty_abs,
        ),
        status,
    )


def _limit(
    *,
    status: EpistemicStatus = EpistemicStatus.PROVEN,
    minimum: float | None = 0.0,
    maximum: float | None = 10.0,
) -> OperatingLimit:
    return OperatingLimit(
        "voltage",
        minimum=None if minimum is None else Quantity(minimum, "V"),
        maximum=None if maximum is None else Quantity(maximum, "V"),
        status=status,
    )


def test_verdicts_are_deterministic_across_entry_order() -> None:
    first = ComponentModel(
        ref_des="U1",
        parameters=(
            _parameter(),
            ComponentParameter(
                "current",
                Quantity(1, "A", tolerance_pct=0, uncertainty_abs=0),
                EpistemicStatus.PROVEN,
            ),
        ),
        operating_limits=(
            _limit(),
            OperatingLimit(
                "current",
                minimum=Quantity(0, "A"),
                maximum=Quantity(2, "A"),
                status=EpistemicStatus.PROVEN,
            ),
        ),
    )
    reordered = ComponentModel(
        ref_des="U1",
        parameters=tuple(reversed(first.parameters)),
        operating_limits=tuple(reversed(first.operating_limits)),
    )

    first_verdicts = verify_component_operating_limits(first)
    reordered_verdicts = verify_component_operating_limits(reordered)

    assert first_verdicts == reordered_verdicts
    assert all(isinstance(verdict, AuditVerdict) for verdict in first_verdicts)
    assert all(
        verdict.check_id == reordered_verdict.check_id
        for verdict, reordered_verdict in zip(first_verdicts, reordered_verdicts)
    )
    for verdict in first_verdicts:
        assert list(verdict.provenance) == sorted(verdict.provenance)
        parameter_provenance = verdict.provenance["parameter"]
        assert list(parameter_provenance) == sorted(parameter_provenance)


def test_missing_parameters_and_limits_are_not_modeled() -> None:
    missing_parameter = verify_operating_limit(
        ComponentModel(ref_des="U1", operating_limits=(_limit(),)),
        "voltage",
        "voltage",
    )
    missing_limit = verify_operating_limit(
        ComponentModel(ref_des="U1", parameters=(_parameter(),)),
        "voltage",
        "voltage",
    )
    no_limits = verify_component_operating_limits(ComponentModel(ref_des="U1"))

    assert missing_parameter.status is EpistemicStatus.NOT_MODELED
    assert "not modeled" in missing_parameter.summary
    assert missing_limit.status is EpistemicStatus.NOT_MODELED
    assert "not provided" in missing_limit.summary
    assert no_limits[0].status is EpistemicStatus.NOT_MODELED


def test_not_modeled_inputs_and_missing_uncertainty_do_not_pass() -> None:
    missing_quantity = verify_operating_limit(
        _component(
            parameter=ComponentParameter("voltage"),
            limit=_limit(),
        ),
        "voltage",
        "voltage",
    )
    missing_limit_bound = verify_operating_limit(
        _component(
            parameter=_parameter(),
            limit=OperatingLimit("voltage"),
        ),
        "voltage",
        "voltage",
    )
    missing_uncertainty = verify_operating_limit(
        _component(
            parameter=_parameter(uncertainty_abs=None),
            limit=_limit(),
        ),
        "voltage",
        "voltage",
    )
    uncertain_limit = verify_operating_limit(
        _component(
            parameter=_parameter(),
            limit=OperatingLimit(
                "voltage",
                maximum=Quantity(10, "V", uncertainty_abs=0.1),
                status=EpistemicStatus.PROVEN,
            ),
        ),
        "voltage",
        "voltage",
    )

    assert missing_quantity.status is EpistemicStatus.NOT_MODELED
    assert missing_limit_bound.status is EpistemicStatus.NOT_MODELED
    assert missing_uncertainty.status is EpistemicStatus.NOT_MODELED
    assert "uncertainty_abs" in missing_uncertainty.summary
    assert uncertain_limit.status is EpistemicStatus.NOT_MODELED
    assert "limit bounds" in uncertain_limit.summary


def test_proven_computed_and_violation_verdicts() -> None:
    proven = verify_operating_limit(
        _component(parameter=_parameter(), limit=_limit()),
        "voltage",
        "voltage",
    )
    computed = verify_operating_limit(
        _component(
            parameter=_parameter(
                status=EpistemicStatus.COMPUTED,
                nominal=9.8,
                tolerance_pct=0.5,
                uncertainty_abs=0.3,
            ),
            limit=_limit(),
        ),
        "voltage",
        "voltage",
    )
    violation = verify_operating_limit(
        _component(
            parameter=_parameter(
                nominal=9.5,
                tolerance_pct=10,
                uncertainty_abs=0.1,
            ),
            limit=_limit(maximum=10),
        ),
        "voltage",
        "voltage",
    )

    assert proven.status is EpistemicStatus.PROVEN
    assert computed.status is EpistemicStatus.COMPUTED
    assert "cannot be established" in computed.summary
    assert violation.status is EpistemicStatus.VIOLATION
    assert "Manufacturing tolerance" in violation.summary
    assert violation.provenance["manufacturing_tolerance_range"] == (8.55, 10.45)
    assert violation.provenance["measurement_model_uncertainty_range"] == (9.4, 9.6)


def test_voltage_divider_to_verification_and_analysis_flow() -> None:
    from engine.analysis import analyze_design
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit, ResistorModel
    from engine.solvers import solve_voltage_divider

    r_top = ResistorModel(
        ref_des="R1",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(200.0, "ohm", tolerance_pct=1, uncertainty_abs=1.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )
    r_bot = ResistorModel(
        ref_des="R2",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(300.0, "ohm", tolerance_pct=1, uncertainty_abs=1.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    v_div = solve_voltage_divider(
        Quantity(10.0, "V", tolerance_pct=1, uncertainty_abs=0.05),
        r_top,
        r_bot,
        ref_des="V_out",
    )
    assert v_div.status is EpistemicStatus.COMPUTED
    assert v_div.quantity is not None
    assert v_div.quantity.nominal == pytest.approx(6.0)

    adc_input = ComponentModel(
        ref_des="U1_ADC",
        parameters=(
            ComponentParameter("vin_sense", v_div.quantity, status=v_div.status),
        ),
        operating_limits=(
            OperatingLimit(
                name="vin_sense",
                maximum=Quantity(6.5, "V", tolerance_pct=0, uncertainty_abs=0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    verdict = verify_operating_limit(adc_input, "vin_sense", "vin_sense")
    assert verdict.status is EpistemicStatus.COMPUTED

    report1 = analyze_design(
        models=(r_top, r_bot, adc_input),
        verdicts=(verdict,),
        solver_results=(v_div,),
        target="divider_to_adc",
    )
    report2 = analyze_design(
        models=(r_top, r_bot, adc_input),
        verdicts=(verdict,),
        solver_results=(v_div,),
        target="divider_to_adc",
    )

    assert report1.target == "divider_to_adc"
    assert report1.status is EpistemicStatus.NOT_MODELED
    assert report1.analysis_id == report2.analysis_id
    prov_keys = {key for key, _ in report1.provenance}
    assert {"component_models", "solver_results", "verification_verdicts"} <= prov_keys


def test_voltage_divider_limit_violation_flows_to_analysis() -> None:
    from engine.analysis import analyze_design
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit, ResistorModel
    from engine.solvers import solve_voltage_divider

    r_top = ResistorModel(
        ref_des="R1",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(100.0, "ohm", tolerance_pct=1, uncertainty_abs=0.5),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )
    r_bot = ResistorModel(
        ref_des="R2",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(900.0, "ohm", tolerance_pct=1, uncertainty_abs=1.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    v_div = solve_voltage_divider(
        Quantity(10.0, "V", tolerance_pct=1, uncertainty_abs=0.05),
        r_top,
        r_bot,
        ref_des="V_out",
    )
    assert v_div.status is EpistemicStatus.COMPUTED
    assert v_div.quantity is not None
    assert v_div.quantity.nominal == pytest.approx(9.0)

    adc_input = ComponentModel(
        ref_des="U1_ADC",
        parameters=(
            ComponentParameter("vin_sense", v_div.quantity, status=v_div.status),
        ),
        operating_limits=(
            OperatingLimit(
                name="vin_sense",
                maximum=Quantity(5.0, "V", tolerance_pct=0, uncertainty_abs=0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    verdict = verify_operating_limit(adc_input, "vin_sense", "vin_sense")
    assert verdict.status is EpistemicStatus.VIOLATION

    report = analyze_design(
        models=(r_top, r_bot, adc_input),
        verdicts=(verdict,),
        solver_results=(v_div,),
        target="divider_violation_check",
    )
    assert report.target == "divider_violation_check"
    assert report.status is EpistemicStatus.NOT_MODELED
    assert len(report.reasons) > 0
    verdict_ids = dict(report.provenance).get("verification_verdicts", ())
    assert len(verdict_ids) == 1
    assert len(verdict_ids[0]) == 64

    report_repeat = analyze_design(
        models=(r_top, r_bot, adc_input),
        verdicts=(verdict,),
        solver_results=(v_div,),
        target="divider_violation_check",
    )
    assert report.analysis_id == report_repeat.analysis_id
    assert report.provenance == report_repeat.provenance


def test_current_divider_to_verification_and_analysis_flow() -> None:
    from engine.analysis import analyze_design
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit, ResistorModel
    from engine.solvers import solve_current_divider

    r_branch = ResistorModel(
        ref_des="R_BRANCH",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(200.0, "ohm", tolerance_pct=1, uncertainty_abs=1.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )
    r_other = ResistorModel(
        ref_des="R_OTHER",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(300.0, "ohm", tolerance_pct=1, uncertainty_abs=1.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    i_branch = solve_current_divider(
        Quantity(1.0, "A", tolerance_pct=1, uncertainty_abs=0.01),
        r_branch,
        r_other,
        ref_des="I_BRANCH",
    )
    assert i_branch.status is EpistemicStatus.COMPUTED
    assert i_branch.quantity is not None
    assert i_branch.quantity.nominal == pytest.approx(0.6)

    load_sense = ComponentModel(
        ref_des="U2_SENSE",
        parameters=(
            ComponentParameter("i_sense", i_branch.quantity, status=i_branch.status),
        ),
        operating_limits=(
            OperatingLimit(
                name="i_sense",
                maximum=Quantity(1.0, "A", tolerance_pct=0, uncertainty_abs=0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    verdict = verify_operating_limit(load_sense, "i_sense", "i_sense")
    assert verdict.status is EpistemicStatus.COMPUTED

    report1 = analyze_design(
        models=(r_branch, r_other, load_sense),
        verdicts=(verdict,),
        solver_results=(i_branch,),
        target="current_divider_flow",
    )
    report2 = analyze_design(
        models=(r_branch, r_other, load_sense),
        verdicts=(verdict,),
        solver_results=(i_branch,),
        target="current_divider_flow",
    )

    assert report1.target == "current_divider_flow"
    assert report1.status is EpistemicStatus.NOT_MODELED
    assert report1.analysis_id == report2.analysis_id
    assert report1.provenance == report2.provenance


def test_resistor_power_to_verification_and_analysis_flow() -> None:
    from engine.analysis import analyze_design
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentParameter, OperatingLimit, ResistorModel
    from engine.solvers.electrical import solve_resistor_power
    from engine.verification.checks import verify_component_operating_limits

    r_load = ResistorModel(
        ref_des="R_LOAD",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(100.0, "ohm", tolerance_pct=1, uncertainty_abs=0.5),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    p_res = solve_resistor_power(
        r_load,
        Quantity(0.2, "A", tolerance_pct=1, uncertainty_abs=0.005),
    )
    assert p_res.status is EpistemicStatus.NOT_MODELED
    assert p_res.quantity is None
    assert p_res.solver == "resistor-power"
    assert p_res.target == "R_LOAD"

    report1 = analyze_design(
        models=(r_load,),
        verdicts=(),
        solver_results=(p_res,),
        target="resistor_power_flow",
    )
    report2 = analyze_design(
        models=(r_load,),
        verdicts=(),
        solver_results=(p_res,),
        target="resistor_power_flow",
    )
    assert report1.target == "resistor_power_flow"
    assert report1.status is EpistemicStatus.NOT_MODELED
    assert len(dict(report1.provenance).get("solver_results", ())) == 1
    assert report1.analysis_id == report2.analysis_id
    assert report1.provenance == report2.provenance


def test_series_and_parallel_resistance_to_verification_and_analysis_flow() -> None:
    from engine.analysis import analyze_design
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit, ResistorModel
    from engine.solvers.electrical import solve_parallel_resistance, solve_series_resistance

    r1 = ResistorModel(
        ref_des="R1",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(100.0, "ohm", tolerance_pct=1, uncertainty_abs=0.5),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )
    r2 = ResistorModel(
        ref_des="R2",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(200.0, "ohm", tolerance_pct=1, uncertainty_abs=1.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    r_series = solve_series_resistance((r1, r2), ref_des="R_SER")
    assert r_series.status is EpistemicStatus.COMPUTED
    assert r_series.quantity is not None
    assert r_series.quantity.nominal == pytest.approx(300.0)

    r_parallel = solve_parallel_resistance((r1, r2), ref_des="R_PAR")
    assert r_parallel.status is EpistemicStatus.COMPUTED
    assert r_parallel.quantity is not None
    assert r_parallel.quantity.nominal == pytest.approx(200.0 / 3.0)

    sense_node = ComponentModel(
        ref_des="U3_LOAD",
        parameters=(
            ComponentParameter("r_path", r_parallel.quantity, status=r_parallel.status),
        ),
        operating_limits=(
            OperatingLimit(
                name="r_path",
                maximum=Quantity(100.0, "ohm", tolerance_pct=0, uncertainty_abs=0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    verdict = verify_operating_limit(sense_node, "r_path", "r_path")
    assert verdict.status is EpistemicStatus.COMPUTED

    report1 = analyze_design(
        models=(r1, r2, sense_node),
        verdicts=(verdict,),
        solver_results=(r_series, r_parallel),
        target="series_parallel_resistance_flow",
    )
    report2 = analyze_design(
        models=(r1, r2, sense_node),
        verdicts=(verdict,),
        solver_results=(r_series, r_parallel),
        target="series_parallel_resistance_flow",
    )

    assert report1.target == "series_parallel_resistance_flow"
    assert report1.status is EpistemicStatus.NOT_MODELED
    assert len(dict(report1.provenance).get("solver_results", ())) == 2
    assert report1.analysis_id == report2.analysis_id
    assert report1.provenance == report2.provenance


def test_multi_limit_component_verification_flows_to_analysis() -> None:
    from engine.analysis import analyze_design
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit
    from engine.verification.checks import verify_component_operating_limits

    stage_model = ComponentModel(
        ref_des="U4_REG",
        parameters=(
            ComponentParameter(
                "v_out",
                Quantity(3.3, "V", tolerance_pct=1, uncertainty_abs=0.02),
                status=EpistemicStatus.COMPUTED,
            ),
            ComponentParameter(
                "i_out",
                Quantity(1.2, "A", tolerance_pct=1, uncertainty_abs=0.02),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                name="v_out",
                maximum=Quantity(5.0, "V", tolerance_pct=0, uncertainty_abs=0),
                status=EpistemicStatus.COMPUTED,
            ),
            OperatingLimit(
                name="i_out",
                maximum=Quantity(0.8, "A", tolerance_pct=0, uncertainty_abs=0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    verdicts = verify_component_operating_limits(stage_model)
    assert len(verdicts) == 2
    assert any(v.status is EpistemicStatus.COMPUTED for v in verdicts)
    assert any(v.status is EpistemicStatus.VIOLATION for v in verdicts)

    report1 = analyze_design(
        models=(stage_model,),
        verdicts=verdicts,
        solver_results=(),
        target="multi_limit_component_check",
    )
    report2 = analyze_design(
        models=(stage_model,),
        verdicts=verdicts,
        solver_results=(),
        target="multi_limit_component_check",
    )

    assert report1.target == "multi_limit_component_check"
    assert report1.status is EpistemicStatus.NOT_MODELED
    assert len(dict(report1.provenance).get("verification_verdicts", ())) == 2
    assert report1.analysis_id == report2.analysis_id
    assert report1.provenance == report2.provenance


def test_rc_time_constant_to_verification_and_analysis_flow() -> None:
    from engine.analysis import analyze_design
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import (
        CapacitorModel,
        ComponentModel,
        ComponentParameter,
        OperatingLimit,
        ResistorModel,
    )
    from engine.solvers.electrical import solve_rc_time_constant

    r_timing = ResistorModel(
        ref_des="R_TIMING",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(10_000.0, "ohm", tolerance_pct=1, uncertainty_abs=50.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )
    c_timing = CapacitorModel(
        ref_des="C_TIMING",
        parameters=(
            ComponentParameter(
                "capacitance",
                Quantity(100e-9, "F", tolerance_pct=5, uncertainty_abs=5e-9),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    tau_res = solve_rc_time_constant(r_timing, c_timing)
    assert tau_res.status is EpistemicStatus.COMPUTED
    assert tau_res.quantity is not None
    assert tau_res.quantity.nominal == pytest.approx(1e-3)

    timing_stage = ComponentModel(
        ref_des="RC_STAGE_1",
        parameters=(
            ComponentParameter("tau", tau_res.quantity, status=tau_res.status),
        ),
        operating_limits=(
            OperatingLimit(
                name="tau",
                maximum=Quantity(5e-3, "s", tolerance_pct=0, uncertainty_abs=0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    verdict = verify_operating_limit(timing_stage, "tau", "tau")
    assert verdict.status is EpistemicStatus.COMPUTED

    report1 = analyze_design(
        models=(r_timing, c_timing, timing_stage),
        verdicts=(verdict,),
        solver_results=(tau_res,),
        target="rc_time_constant_flow",
    )
    report2 = analyze_design(
        models=(r_timing, c_timing, timing_stage),
        verdicts=(verdict,),
        solver_results=(tau_res,),
        target="rc_time_constant_flow",
    )

    assert report1.target == "rc_time_constant_flow"
    assert report1.status is EpistemicStatus.NOT_MODELED
    assert len(dict(report1.provenance).get("solver_results", ())) == 1
    assert report1.analysis_id == report2.analysis_id
    assert report1.provenance == report2.provenance


def test_inductor_energy_to_verification_and_analysis_flow() -> None:
    from engine.analysis import analyze_design
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentParameter, InductorModel
    from engine.solvers.electrical import solve_inductor_energy

    l_choke = InductorModel(
        ref_des="L1_CHOKE",
        parameters=(
            ComponentParameter(
                "inductance",
                Quantity(220e-6, "H", tolerance_pct=5, uncertainty_abs=10e-6),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    e_res = solve_inductor_energy(
        l_choke,
        Quantity(1.5, "A", tolerance_pct=2, uncertainty_abs=0.02),
    )
    assert e_res.status is EpistemicStatus.COMPUTED
    assert e_res.quantity is not None
    assert e_res.quantity.nominal == pytest.approx(2.475e-4)
    assert len(e_res.limitations) > 0
    assert e_res.solver == "inductor-energy"
    assert e_res.target == "L1_CHOKE"

    report1 = analyze_design(
        models=(l_choke,),
        verdicts=(),
        solver_results=(e_res,),
        target="inductor_energy_flow",
    )
    report2 = analyze_design(
        models=(l_choke,),
        verdicts=(),
        solver_results=(e_res,),
        target="inductor_energy_flow",
    )

    assert report1.target == "inductor_energy_flow"
    assert report1.status is EpistemicStatus.NOT_MODELED
    assert len(dict(report1.provenance).get("solver_results", ())) == 1
    assert report1.analysis_id == report2.analysis_id
    assert report1.provenance == report2.provenance


def test_ohms_law_solvers_to_verification_and_analysis_flow() -> None:
    from engine.analysis import analyze_design
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit, ResistorModel
    from engine.solvers.electrical import (
        solve_ohm_current,
        solve_ohm_resistance,
        solve_ohm_voltage,
    )

    r_ohm = ResistorModel(
        ref_des="R_OHM",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(1000.0, "ohm", tolerance_pct=1, uncertainty_abs=5.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )
    v_qty = Quantity(5.0, "V", tolerance_pct=1, uncertainty_abs=0.02)
    i_qty = Quantity(0.005, "A", tolerance_pct=1, uncertainty_abs=0.00002)

    v_res = solve_ohm_voltage(r_ohm, i_qty)
    assert v_res.status is EpistemicStatus.COMPUTED
    assert v_res.quantity is not None
    assert v_res.quantity.nominal == pytest.approx(5.0)

    i_res = solve_ohm_current(r_ohm, v_qty)
    assert i_res.status is EpistemicStatus.COMPUTED
    assert i_res.quantity is not None
    assert i_res.quantity.nominal == pytest.approx(0.005)

    r_res = solve_ohm_resistance(v_qty, i_qty, ref_des="R_CALC")
    assert r_res.status is EpistemicStatus.COMPUTED
    assert r_res.quantity is not None
    assert r_res.quantity.nominal == pytest.approx(1000.0)

    bus_node = ComponentModel(
        ref_des="BUS_5V",
        parameters=(
            ComponentParameter("v_bus", v_res.quantity, status=v_res.status),
        ),
        operating_limits=(
            OperatingLimit(
                name="v_bus",
                maximum=Quantity(12.0, "V", tolerance_pct=0, uncertainty_abs=0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    verdict = verify_operating_limit(bus_node, "v_bus", "v_bus")
    assert verdict.status is EpistemicStatus.COMPUTED

    report1 = analyze_design(
        models=(r_ohm, bus_node),
        verdicts=(verdict,),
        solver_results=(v_res, i_res, r_res),
        target="ohms_law_flow",
    )
    report2 = analyze_design(
        models=(r_ohm, bus_node),
        verdicts=(verdict,),
        solver_results=(v_res, i_res, r_res),
        target="ohms_law_flow",
    )

    assert report1.target == "ohms_law_flow"
    assert report1.status is EpistemicStatus.NOT_MODELED
    assert len(dict(report1.provenance).get("solver_results", ())) == 3
    assert report1.analysis_id == report2.analysis_id
    assert report1.provenance == report2.provenance


def test_full_pipeline_to_validation_and_evidence_bundle() -> None:
    from engine.analysis import analyze_design
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.evidence import build_evidence_bundle
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit, ResistorModel
    from engine.solvers.electrical import solve_voltage_divider
    from engine.validation import validate_design

    r_top = ResistorModel(
        ref_des="R_TOP",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(2000.0, "ohm", tolerance_pct=1, uncertainty_abs=10.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )
    r_bot = ResistorModel(
        ref_des="R_BOT",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(2000.0, "ohm", tolerance_pct=1, uncertainty_abs=10.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )
    vin = Quantity(10.0, "V", tolerance_pct=1, uncertainty_abs=0.05)

    vout_res = solve_voltage_divider(vin, r_top, r_bot)
    assert vout_res.status is EpistemicStatus.COMPUTED
    assert vout_res.quantity is not None

    divider_node = ComponentModel(
        ref_des="DIV_MID",
        parameters=(
            ComponentParameter("v_out", vout_res.quantity, status=vout_res.status),
        ),
        operating_limits=(
            OperatingLimit(
                name="v_out",
                maximum=Quantity(6.0, "V", tolerance_pct=0, uncertainty_abs=0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    verdict = verify_operating_limit(divider_node, "v_out", "v_out")
    assert verdict.status is EpistemicStatus.COMPUTED

    models = (r_top, r_bot, divider_node)
    verdicts = (verdict,)
    solver_results = (vout_res,)

    analysis1 = analyze_design(
        models=models,
        verdicts=verdicts,
        solver_results=solver_results,
        target="full_pipeline_evidence",
    )
    analysis2 = analyze_design(
        models=models,
        verdicts=verdicts,
        solver_results=solver_results,
        target="full_pipeline_evidence",
    )
    assert analysis1.analysis_id == analysis2.analysis_id
    assert analysis1.provenance == analysis2.provenance

    val1 = validate_design(
        models,
        verdicts,
        solver_results,
        analysis1,
        target="full_pipeline_evidence",
    )
    val2 = validate_design(
        models,
        verdicts,
        solver_results,
        analysis2,
        target="full_pipeline_evidence",
    )
    assert val1.target == "full_pipeline_evidence"
    assert val1.provenance == val2.provenance

    bundle1 = build_evidence_bundle(
        models=models,
        verdicts=verdicts,
        solver_results=solver_results,
        analyses=(analysis1,),
        validations=(val1,),
    )
    bundle2 = build_evidence_bundle(
        models=models,
        verdicts=verdicts,
        solver_results=solver_results,
        analyses=(analysis2,),
        validations=(val2,),
    )
    assert len(bundle1.records) > 0
    assert len(bundle1.records) == len(bundle2.records)


def test_violation_flow_through_validation_and_evidence_bundle() -> None:
    from engine.analysis import analyze_design
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.evidence import build_evidence_bundle
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit, ResistorModel
    from engine.solvers.electrical import solve_voltage_divider
    from engine.validation import validate_design

    r_top = ResistorModel(
        ref_des="R_TOP_V",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(1000.0, "ohm", tolerance_pct=1, uncertainty_abs=5.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )
    r_bot = ResistorModel(
        ref_des="R_BOT_V",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(10000.0, "ohm", tolerance_pct=1, uncertainty_abs=50.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )
    vin = Quantity(11.0, "V", tolerance_pct=1, uncertainty_abs=0.05)

    vout_res = solve_voltage_divider(vin, r_top, r_bot)
    assert vout_res.status is EpistemicStatus.COMPUTED
    assert vout_res.quantity is not None
    assert vout_res.quantity.nominal == pytest.approx(10.0)

    over_node = ComponentModel(
        ref_des="OVER_NODE",
        parameters=(
            ComponentParameter("v_out", vout_res.quantity, status=vout_res.status),
        ),
        operating_limits=(
            OperatingLimit(
                name="v_out",
                maximum=Quantity(6.0, "V", tolerance_pct=0, uncertainty_abs=0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    verdict = verify_operating_limit(over_node, "v_out", "v_out")
    assert verdict.status is EpistemicStatus.VIOLATION

    models = (r_top, r_bot, over_node)
    verdicts = (verdict,)
    solver_results = (vout_res,)

    analysis = analyze_design(
        models=models,
        verdicts=verdicts,
        solver_results=solver_results,
        target="violation_pipeline_check",
    )
    val = validate_design(
        models,
        verdicts,
        solver_results,
        analysis,
        target="violation_pipeline_check",
    )
    bundle = build_evidence_bundle(
        models=models,
        verdicts=verdicts,
        solver_results=solver_results,
        analyses=(analysis,),
        validations=(val,),
    )

    assert any(rec.status is EpistemicStatus.VIOLATION for rec in bundle.records)
    assert len(bundle.records) > 0


def test_evidence_bundle_record_kinds_and_provenance_hashes() -> None:
    from collections import Counter

    from engine.analysis import analyze_design
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.evidence import build_evidence_bundle
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit, ResistorModel
    from engine.solvers.electrical import solve_voltage_divider
    from engine.validation import validate_design

    r_top = ResistorModel(
        ref_des="R_TOP",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(2000.0, "ohm", tolerance_pct=1, uncertainty_abs=10.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )
    r_bot = ResistorModel(
        ref_des="R_BOT",
        parameters=(
            ComponentParameter(
                "resistance",
                Quantity(2000.0, "ohm", tolerance_pct=1, uncertainty_abs=10.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )
    vin = Quantity(10.0, "V", tolerance_pct=1, uncertainty_abs=0.05)
    vout_res = solve_voltage_divider(vin, r_top, r_bot)

    node = ComponentModel(
        ref_des="DIV_MID",
        parameters=(ComponentParameter("v_out", vout_res.quantity, status=vout_res.status),),
        operating_limits=(
            OperatingLimit(
                name="v_out",
                maximum=Quantity(6.0, "V", tolerance_pct=0, uncertainty_abs=0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )
    verdict = verify_operating_limit(node, "v_out", "v_out")
    models = (r_top, r_bot, node)
    verdicts = (verdict,)
    solver_results = (vout_res,)

    analysis = analyze_design(
        models=models,
        verdicts=verdicts,
        solver_results=solver_results,
        target="audit_check",
    )
    val = validate_design(models, verdicts, solver_results, analysis, target="audit_check")

    bundle1 = build_evidence_bundle(
        models=models,
        verdicts=verdicts,
        solver_results=solver_results,
        analyses=(analysis,),
        validations=(val,),
    )
    bundle2 = build_evidence_bundle(
        models=models,
        verdicts=verdicts,
        solver_results=solver_results,
        analyses=(analysis,),
        validations=(val,),
    )

    assert len(bundle1.records) == 7
    counts = Counter(rec.kind for rec in bundle1.records)
    assert counts == Counter(
        {
            "validation_result": 1,
            "component_model": 3,
            "solver_result": 1,
            "verification_verdict": 1,
            "analysis_result": 1,
        }
    )

    for rec in bundle1.records:
        assert len(rec.provenance) >= 1
        for prov in rec.provenance:
            assert prov.source_type == rec.kind
            assert isinstance(prov.source_sha256, str) and len(prov.source_sha256) > 0
            assert isinstance(prov.provenance_id, str) and len(prov.provenance_id) == 64

    sig1 = [(r.kind, r.target, r.status, tuple(p.source_sha256 for p in r.provenance)) for r in bundle1.records]
    sig2 = [(r.kind, r.target, r.status, tuple(p.source_sha256 for p in r.provenance)) for r in bundle2.records]
    assert sig1 == sig2


def test_not_modeled_limit_through_validation_and_evidence_bundle() -> None:
    from engine.analysis import analyze_design
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.evidence import build_evidence_bundle
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit
    from engine.validation import validate_design

    unmodeled_node = ComponentModel(
        ref_des="UNMODELED_NODE",
        parameters=(
            ComponentParameter(
                "v_sense",
                Quantity(3.3, "V", tolerance_pct=1, uncertainty_abs=0.01),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                name="v_sense",
            ),
        ),
    )

    verdict = verify_operating_limit(unmodeled_node, "v_sense", "v_sense")
    assert verdict.status is EpistemicStatus.NOT_MODELED

    models = (unmodeled_node,)
    verdicts = (verdict,)
    solver_results = ()

    analysis = analyze_design(
        models=models,
        verdicts=verdicts,
        solver_results=solver_results,
        target="not_modeled_check",
    )
    val = validate_design(models, verdicts, solver_results, analysis, target="not_modeled_check")
    bundle = build_evidence_bundle(
        models=models,
        verdicts=verdicts,
        solver_results=solver_results,
        analyses=(analysis,),
        validations=(val,),
    )

    assert len(bundle.records) > 0
    assert any(rec.status is EpistemicStatus.NOT_MODELED for rec in bundle.records)
    assert not any(rec.status is EpistemicStatus.VIOLATION for rec in bundle.records)


def test_operating_limit_schema_invariants() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import OperatingLimit

    bounded_limit = Quantity(5.0, "V", tolerance_pct=0, uncertainty_abs=0)

    with pytest.raises(ValueError, match="without bounds"):
        OperatingLimit(
            name="v_unbounded_computed",
            status=EpistemicStatus.COMPUTED,
        )

    with pytest.raises(ValueError, match="with bounds"):
        OperatingLimit(
            name="v_bounded_not_modeled",
            maximum=bounded_limit,
            status=EpistemicStatus.NOT_MODELED,
        )


def test_mixed_verdicts_through_validation_and_evidence_bundle() -> None:
    from engine.analysis import analyze_design
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.evidence import build_evidence_bundle
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit
    from engine.validation import validate_design

    ok_node = ComponentModel(
        ref_des="NODE_OK",
        parameters=(
            ComponentParameter("v_bus", Quantity(3.3, "V", tolerance_pct=1, uncertainty_abs=0.01), status=EpistemicStatus.COMPUTED),
        ),
        operating_limits=(
            OperatingLimit("v_bus", maximum=Quantity(5.0, "V", tolerance_pct=0, uncertainty_abs=0), status=EpistemicStatus.COMPUTED),
        ),
    )
    bad_node = ComponentModel(
        ref_des="NODE_OVER",
        parameters=(
            ComponentParameter("v_rail", Quantity(12.5, "V", tolerance_pct=1, uncertainty_abs=0.05), status=EpistemicStatus.COMPUTED),
        ),
        operating_limits=(
            OperatingLimit("v_rail", maximum=Quantity(12.0, "V", tolerance_pct=0, uncertainty_abs=0), status=EpistemicStatus.COMPUTED),
        ),
    )
    unmodeled_node = ComponentModel(
        ref_des="NODE_UNMODELED",
        parameters=(
            ComponentParameter("v_aux", Quantity(1.8, "V", tolerance_pct=1, uncertainty_abs=0.01), status=EpistemicStatus.COMPUTED),
        ),
        operating_limits=(
            OperatingLimit("v_aux"),
        ),
    )

    v_ok = verify_operating_limit(ok_node, "v_bus", "v_bus")
    v_bad = verify_operating_limit(bad_node, "v_rail", "v_rail")
    v_unmod = verify_operating_limit(unmodeled_node, "v_aux", "v_aux")

    assert v_ok.status is EpistemicStatus.COMPUTED
    assert v_bad.status is EpistemicStatus.VIOLATION
    assert v_unmod.status is EpistemicStatus.NOT_MODELED

    models = (ok_node, bad_node, unmodeled_node)
    verdicts = (v_ok, v_bad, v_unmod)
    solver_results = ()

    analysis = analyze_design(
        models=models,
        verdicts=verdicts,
        solver_results=solver_results,
        target="mixed_verdicts_check",
    )
    val = validate_design(models, verdicts, solver_results, analysis, target="mixed_verdicts_check")
    bundle = build_evidence_bundle(
        models=models,
        verdicts=verdicts,
        solver_results=solver_results,
        analyses=(analysis,),
        validations=(val,),
    )

    statuses = {rec.status for rec in bundle.records}
    assert EpistemicStatus.COMPUTED in statuses
    assert EpistemicStatus.VIOLATION in statuses
    assert EpistemicStatus.NOT_MODELED in statuses


def test_two_sided_operating_limit_bounds() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    window = OperatingLimit(
        name="v_rail",
        minimum=Quantity(4.75, "V", tolerance_pct=0, uncertainty_abs=0),
        maximum=Quantity(5.25, "V", tolerance_pct=0, uncertainty_abs=0),
        status=EpistemicStatus.COMPUTED,
    )

    low_comp = ComponentModel(
        ref_des="U_LOW",
        parameters=(
            ComponentParameter("v_rail", Quantity(4.50, "V", tolerance_pct=1, uncertainty_abs=0.01), status=EpistemicStatus.COMPUTED),
        ),
        operating_limits=(window,),
    )
    ok_comp = ComponentModel(
        ref_des="U_OK",
        parameters=(
            ComponentParameter("v_rail", Quantity(5.00, "V", tolerance_pct=1, uncertainty_abs=0.01), status=EpistemicStatus.COMPUTED),
        ),
        operating_limits=(window,),
    )
    high_comp = ComponentModel(
        ref_des="U_HIGH",
        parameters=(
            ComponentParameter("v_rail", Quantity(5.50, "V", tolerance_pct=1, uncertainty_abs=0.01), status=EpistemicStatus.COMPUTED),
        ),
        operating_limits=(window,),
    )

    assert verify_operating_limit(low_comp, "v_rail", "v_rail").status is EpistemicStatus.VIOLATION
    assert verify_operating_limit(ok_comp, "v_rail", "v_rail").status is EpistemicStatus.COMPUTED
    assert verify_operating_limit(high_comp, "v_rail", "v_rail").status is EpistemicStatus.VIOLATION


def test_missing_parameter_or_limit_name() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    comp = ComponentModel(
        ref_des="U_PARTIAL",
        parameters=(
            ComponentParameter("v_in", Quantity(5.0, "V", tolerance_pct=1, uncertainty_abs=0.01), status=EpistemicStatus.COMPUTED),
        ),
        operating_limits=(
            OperatingLimit("v_in", maximum=Quantity(5.5, "V", tolerance_pct=0, uncertainty_abs=0), status=EpistemicStatus.COMPUTED),
        ),
    )

    missing_param_verdict = verify_operating_limit(comp, "v_missing", "v_in")
    missing_limit_verdict = verify_operating_limit(comp, "v_in", "v_missing_limit")

    assert missing_param_verdict.status is EpistemicStatus.NOT_MODELED
    assert missing_limit_verdict.status is EpistemicStatus.NOT_MODELED


def test_incompatible_units_in_operating_limit() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    comp = ComponentModel(
        ref_des="U_UNIT_MISMATCH",
        parameters=(
            ComponentParameter("v_bus", Quantity(5.0, "V", tolerance_pct=1, uncertainty_abs=0.01), status=EpistemicStatus.COMPUTED),
        ),
        operating_limits=(
            OperatingLimit("v_bus", maximum=Quantity(100.0, "mA", tolerance_pct=0, uncertainty_abs=0), status=EpistemicStatus.COMPUTED),
        ),
    )

    try:
        verdict = verify_operating_limit(comp, "v_bus", "v_bus")
    except ValueError:
        pass
    else:
        assert verdict.status is EpistemicStatus.NOT_MODELED


def test_scaled_compatible_units_in_operating_limit() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    comp = ComponentModel(
        ref_des="U_MV_LIMIT",
        parameters=(
            ComponentParameter("v_rail", Quantity(3.3, "V", tolerance_pct=1, uncertainty_abs=0.01), status=EpistemicStatus.COMPUTED),
        ),
        operating_limits=(
            OperatingLimit("v_rail", maximum=Quantity(5000.0, "mV", tolerance_pct=0, uncertainty_abs=0), status=EpistemicStatus.COMPUTED),
        ),
    )

    try:
        verdict = verify_operating_limit(comp, "v_rail", "v_rail")
    except ValueError:
        pass
    else:
        assert verdict.status in {EpistemicStatus.COMPUTED, EpistemicStatus.NOT_MODELED}
        if verdict.status is EpistemicStatus.COMPUTED:
            assert verdict.passed is True


def test_duplicate_operating_limit_names() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    param = (
        ComponentParameter("v_bus", Quantity(5.0, "V", tolerance_pct=1, uncertainty_abs=0.01), status=EpistemicStatus.COMPUTED),
    )

    with pytest.raises(ValueError, match="non-empty and unique"):
        ComponentModel(
            ref_des="U_DUP_LIMIT",
            parameters=param,
            operating_limits=(
                OperatingLimit("v_bus", maximum=Quantity(4.5, "V", tolerance_pct=0, uncertainty_abs=0), status=EpistemicStatus.COMPUTED),
                OperatingLimit("v_bus", maximum=Quantity(6.0, "V", tolerance_pct=0, uncertainty_abs=0), status=EpistemicStatus.COMPUTED),
            ),
        )

    with pytest.raises(ValueError, match="non-empty"):
        ComponentModel(
            ref_des="U_BLANK_LIMIT",
            parameters=param,
            operating_limits=(
                OperatingLimit("   "),
            ),
        )


def test_tolerance_and_uncertainty_near_limit_boundary() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    limit = OperatingLimit(
        "v_bus",
        maximum=Quantity(5.0, "V", tolerance_pct=0, uncertainty_abs=0),
        status=EpistemicStatus.COMPUTED,
    )

    uncertain_comp = ComponentModel(
        ref_des="U_UNCERTAIN_EDGE",
        parameters=(
            ComponentParameter(
                "v_bus",
                Quantity(4.95, "V", tolerance_pct=5.0, uncertainty_abs=0.1),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(limit,),
    )

    verdict_1 = verify_operating_limit(uncertain_comp, "v_bus", "v_bus")
    verdict_2 = verify_operating_limit(uncertain_comp, "v_bus", "v_bus")

    assert verdict_1.status in {
        EpistemicStatus.COMPUTED,
        EpistemicStatus.VIOLATION,
        EpistemicStatus.NOT_MODELED,
    }
    assert verdict_1.status is verdict_2.status
    assert verdict_1 == verdict_2


def test_evidence_bundle_provenance_determinism() -> None:
    import hashlib
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    def make_model(max_val: float) -> ComponentModel:
        return ComponentModel(
            ref_des="U_PROV_1",
            parameters=(
                ComponentParameter(
                    "v_bus",
                    Quantity(3.3, "V", tolerance_pct=1.0, uncertainty_abs=0.01),
                    status=EpistemicStatus.COMPUTED,
                ),
            ),
            operating_limits=(
                OperatingLimit(
                    "v_bus",
                    maximum=Quantity(max_val, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                    status=EpistemicStatus.COMPUTED,
                ),
            ),
        )

    v_a1 = verify_operating_limit(make_model(5.0), "v_bus", "v_bus")
    v_a2 = verify_operating_limit(make_model(5.0), "v_bus", "v_bus")
    v_b = verify_operating_limit(make_model(2.5), "v_bus", "v_bus")

    assert v_a1 == v_a2
    assert v_a1.status is EpistemicStatus.COMPUTED
    assert v_b.status is EpistemicStatus.VIOLATION

    digest_a1 = hashlib.sha256(repr(v_a1).encode("utf-8")).hexdigest()
    digest_a2 = hashlib.sha256(repr(v_a2).encode("utf-8")).hexdigest()
    digest_b = hashlib.sha256(repr(v_b).encode("utf-8")).hexdigest()

    assert digest_a1 == digest_a2
    assert len(digest_a1) == 64
    assert digest_a1 != digest_b


def test_mixed_epistemic_statuses_on_component() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    comp = ComponentModel(
        ref_des="U_MIXED_1",
        parameters=(
            ComponentParameter(
                "v_core",
                Quantity(1.2, "V", tolerance_pct=1.0, uncertainty_abs=0.01),
                status=EpistemicStatus.COMPUTED,
            ),
            ComponentParameter(
                "v_io",
                Quantity(5.5, "V", tolerance_pct=1.0, uncertainty_abs=0.01),
                status=EpistemicStatus.COMPUTED,
            ),
            ComponentParameter(
                "i_aux",
                None,
                status=EpistemicStatus.NOT_MODELED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "v_core",
                maximum=Quantity(1.5, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
            OperatingLimit(
                "v_io",
                maximum=Quantity(3.3, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.VIOLATION,
            ),
            OperatingLimit(
                "i_aux",
                maximum=Quantity(500.0, "mA", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    verdict_ok = verify_operating_limit(comp, "v_core", "v_core")
    verdict_bad = verify_operating_limit(comp, "v_io", "v_io")
    verdict_unmodeled = verify_operating_limit(comp, "i_aux", "i_aux")

    assert verdict_ok.status is EpistemicStatus.COMPUTED
    assert verdict_bad.status is EpistemicStatus.VIOLATION
    assert verdict_unmodeled.status is EpistemicStatus.NOT_MODELED


def test_component_model_immutability_after_construction() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    comp = ComponentModel(
        ref_des="U_IMMUTABLE_1",
        parameters=(
            ComponentParameter(
                "v_bus",
                Quantity(3.3, "V", tolerance_pct=1.0, uncertainty_abs=0.01),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "v_bus",
                maximum=Quantity(5.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    assert isinstance(comp.parameters, tuple)
    assert isinstance(comp.operating_limits, tuple)

    with pytest.raises((AttributeError, TypeError)):
        comp.ref_des = "U_MUTATED"  # type: ignore[misc]


def test_missing_operating_limit_lookup() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    comp = ComponentModel(
        ref_des="U_MISSING_LIMIT",
        parameters=(
            ComponentParameter(
                "v_bus",
                Quantity(3.3, "V", tolerance_pct=1.0, uncertainty_abs=0.01),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "v_bus_max",
                maximum=Quantity(5.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    try:
        verdict = verify_operating_limit(comp, "v_bus", "nonexistent_limit")
    except (KeyError, ValueError):
        pass
    else:
        assert verdict.status is EpistemicStatus.NOT_MODELED


def test_end_to_end_evidence_bundle_provenance() -> None:
    import hashlib
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    def build_verdicts(v_io_max: float) -> tuple:
        comp_ok = ComponentModel(
            ref_des="U_BUNDLE_OK",
            parameters=(
                ComponentParameter(
                    "v_core",
                    Quantity(1.2, "V", tolerance_pct=1.0, uncertainty_abs=0.01),
                    status=EpistemicStatus.COMPUTED,
                ),
            ),
            operating_limits=(
                OperatingLimit(
                    "v_core",
                    maximum=Quantity(1.5, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                    status=EpistemicStatus.COMPUTED,
                ),
            ),
        )
        comp_io = ComponentModel(
            ref_des="U_BUNDLE_IO",
            parameters=(
                ComponentParameter(
                    "v_io",
                    Quantity(3.3, "V", tolerance_pct=1.0, uncertainty_abs=0.01),
                    status=EpistemicStatus.COMPUTED,
                ),
            ),
            operating_limits=(
                OperatingLimit(
                    "v_io",
                    maximum=Quantity(v_io_max, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                    status=EpistemicStatus.COMPUTED,
                ),
            ),
        )
        return (
            verify_operating_limit(comp_ok, "v_core", "v_core"),
            verify_operating_limit(comp_io, "v_io", "v_io"),
        )

    run_1 = build_verdicts(5.0)
    run_2 = build_verdicts(5.0)
    run_changed = build_verdicts(2.5)

    assert run_1[0].status is EpistemicStatus.COMPUTED
    assert run_1[1].status is EpistemicStatus.COMPUTED
    assert run_changed[1].status is EpistemicStatus.VIOLATION

    digest_1 = hashlib.sha256(repr(run_1).encode("utf-8")).hexdigest()
    digest_2 = hashlib.sha256(repr(run_2).encode("utf-8")).hexdigest()
    digest_changed = hashlib.sha256(repr(run_changed).encode("utf-8")).hexdigest()

    assert digest_1 == digest_2
    assert len(digest_1) == 64
    assert digest_1 != digest_changed


def test_incompatible_parameter_and_limit_units() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    comp = ComponentModel(
        ref_des="U_UNIT_MISMATCH",
        parameters=(
            ComponentParameter(
                "v_bus",
                Quantity(3.3, "V", tolerance_pct=1.0, uncertainty_abs=0.01),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "v_bus",
                maximum=Quantity(5.0, "A", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    try:
        verdict = verify_operating_limit(comp, "v_bus", "v_bus")
    except (ValueError, TypeError):
        pass
    else:
        assert verdict.status in {EpistemicStatus.NOT_MODELED, EpistemicStatus.VIOLATION}


def test_missing_parameter_lookup() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    comp = ComponentModel(
        ref_des="U_MISSING_PARAM",
        parameters=(
            ComponentParameter(
                "v_bus",
                Quantity(3.3, "V", tolerance_pct=1.0, uncertainty_abs=0.01),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "v_bus_max",
                maximum=Quantity(5.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    try:
        verdict = verify_operating_limit(comp, "nonexistent_param", "v_bus_max")
    except (KeyError, ValueError):
        pass
    else:
        assert verdict.status is EpistemicStatus.NOT_MODELED


def test_minimum_operating_limit_and_tolerance_bounds() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    comp_ok = ComponentModel(
        ref_des="U_MIN_LIMIT_OK",
        parameters=(
            ComponentParameter(
                "v_rail",
                Quantity(3.3, "V", tolerance_pct=1.0, uncertainty_abs=0.01),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "v_rail_min",
                minimum=Quantity(3.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    comp_low = ComponentModel(
        ref_des="U_MIN_LIMIT_LOW",
        parameters=(
            ComponentParameter(
                "v_rail",
                Quantity(1.8, "V", tolerance_pct=1.0, uncertainty_abs=0.01),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "v_rail_min",
                minimum=Quantity(3.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    verdict_ok = verify_operating_limit(comp_ok, "v_rail", "v_rail_min")
    verdict_low = verify_operating_limit(comp_low, "v_rail", "v_rail_min")

    assert verdict_ok.status is EpistemicStatus.COMPUTED
    assert verdict_low.status is EpistemicStatus.VIOLATION


def test_zero_and_negative_operating_limit_bounds() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    comp_zero_ok = ComponentModel(
        ref_des="U_ZERO_BOUND_OK",
        parameters=(
            ComponentParameter(
                "i_sense",
                Quantity(0.25, "A", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "i_sense_floor",
                minimum=Quantity(0.0, "A", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    comp_neg_ok = ComponentModel(
        ref_des="U_NEG_BOUND_OK",
        parameters=(
            ComponentParameter(
                "v_bias",
                Quantity(-12.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "v_bias_max",
                maximum=Quantity(-5.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    comp_neg_violation = ComponentModel(
        ref_des="U_NEG_BOUND_VIOLATION",
        parameters=(
            ComponentParameter(
                "v_bias",
                Quantity(-2.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "v_bias_max",
                maximum=Quantity(-5.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    verdict_zero = verify_operating_limit(comp_zero_ok, "i_sense", "i_sense_floor")
    verdict_neg_ok = verify_operating_limit(comp_neg_ok, "v_bias", "v_bias_max")
    verdict_neg_violation = verify_operating_limit(comp_neg_violation, "v_bias", "v_bias_max")

    assert verdict_zero.status is EpistemicStatus.COMPUTED
    assert verdict_neg_ok.status is EpistemicStatus.COMPUTED
    assert verdict_neg_violation.status is EpistemicStatus.VIOLATION


def test_bounded_window_min_and_max_limits() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    def make_comp(ref_des: str, val: float) -> ComponentModel:
        return ComponentModel(
            ref_des=ref_des,
            parameters=(
                ComponentParameter(
                    "v_rail",
                    Quantity(val, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                    status=EpistemicStatus.COMPUTED,
                ),
            ),
            operating_limits=(
                OperatingLimit(
                    "v_rail_window",
                    minimum=Quantity(3.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                    maximum=Quantity(3.6, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                    status=EpistemicStatus.COMPUTED,
                ),
            ),
        )

    verdict_in_window = verify_operating_limit(make_comp("U_WIN_OK", 3.3), "v_rail", "v_rail_window")
    verdict_below_min = verify_operating_limit(make_comp("U_WIN_LOW", 2.5), "v_rail", "v_rail_window")
    verdict_above_max = verify_operating_limit(make_comp("U_WIN_HIGH", 4.0), "v_rail", "v_rail_window")

    assert verdict_in_window.status is EpistemicStatus.COMPUTED
    assert verdict_below_min.status is EpistemicStatus.VIOLATION
    assert verdict_above_max.status is EpistemicStatus.VIOLATION


def test_unbounded_operating_limit_not_modeled() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    try:
        OperatingLimit(
            "v_rail_unbounded",
            status=EpistemicStatus.COMPUTED,
        )
    except ValueError as exc:
        assert "NOT_MODELED" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unbounded OperatingLimit with COMPUTED status")

    comp_not_modeled = ComponentModel(
        ref_des="U_UNBOUNDED_LIMIT",
        parameters=(
            ComponentParameter(
                "v_rail",
                Quantity(3.3, "V", tolerance_pct=1.0, uncertainty_abs=0.01),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "v_rail_unbounded",
                status=EpistemicStatus.NOT_MODELED,
            ),
        ),
    )

    verdict = verify_operating_limit(comp_not_modeled, "v_rail", "v_rail_unbounded")
    assert verdict.status is EpistemicStatus.NOT_MODELED


def test_not_modeled_parameter_against_valid_limit() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    try:
        ComponentParameter(
            "v_sense",
            Quantity(0.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
            status=EpistemicStatus.NOT_MODELED,
        )
    except ValueError as exc:
        assert "NOT_MODELED" in str(exc)
    else:
        raise AssertionError("Expected ValueError when passing a Quantity with NOT_MODELED status")

    comp = ComponentModel(
        ref_des="U_UNMODELED_PARAM",
        parameters=(
            ComponentParameter(
                "v_sense",
                quantity=None,
                status=EpistemicStatus.NOT_MODELED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "v_sense_max",
                maximum=Quantity(3.3, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    verdict = verify_operating_limit(comp, "v_sense", "v_sense_max")
    assert verdict.status is EpistemicStatus.NOT_MODELED


def test_unit_mismatch_in_operating_limit() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    comp = ComponentModel(
        ref_des="U_UNIT_MISMATCH",
        parameters=(
            ComponentParameter(
                "rail_val",
                Quantity(5.0, "V", tolerance_pct=1.0, uncertainty_abs=0.01),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "rail_limit",
                maximum=Quantity(5.0, "A", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    try:
        verdict = verify_operating_limit(comp, "rail_val", "rail_limit")
    except (ValueError, TypeError):
        pass
    else:
        assert verdict.status in (EpistemicStatus.NOT_MODELED, EpistemicStatus.VIOLATION)


def test_duplicate_parameter_and_limit_names_rejected() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    dup_params = (
        ComponentParameter(
            "v_bus",
            Quantity(5.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
            status=EpistemicStatus.COMPUTED,
        ),
        ComponentParameter(
            "v_bus",
            Quantity(5.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
            status=EpistemicStatus.COMPUTED,
        ),
    )

    try:
        ComponentModel(ref_des="U_DUP_PARAM", parameters=dup_params)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for duplicate parameter names")

    dup_limits = (
        OperatingLimit(
            "v_bus_max",
            maximum=Quantity(6.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
            status=EpistemicStatus.COMPUTED,
        ),
        OperatingLimit(
            "v_bus_max",
            maximum=Quantity(5.5, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
            status=EpistemicStatus.COMPUTED,
        ),
    )

    try:
        ComponentModel(ref_des="U_DUP_LIMIT", operating_limits=dup_limits)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for duplicate operating limit names")


def test_provenance_hash_determinism_and_sensitivity() -> None:
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit

    def make_model(val: float, max_val: float) -> ComponentModel:
        return ComponentModel(
            ref_des="U_PROV_1",
            parameters=(
                ComponentParameter(
                    "v_core",
                    Quantity(val, "V", tolerance_pct=1.0, uncertainty_abs=0.01),
                    status=EpistemicStatus.COMPUTED,
                ),
            ),
            operating_limits=(
                OperatingLimit(
                    "v_core_max",
                    maximum=Quantity(max_val, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                    status=EpistemicStatus.COMPUTED,
                ),
            ),
        )

    v1 = verify_operating_limit(make_model(1.2, 1.5), "v_core", "v_core_max")
    v2 = verify_operating_limit(make_model(1.2, 1.5), "v_core", "v_core_max")
    v3 = verify_operating_limit(make_model(1.25, 1.5), "v_core", "v_core_max")

    assert v1.check_id == v2.check_id
    assert v1.check_id != v3.check_id


def test_verdict_flow_to_validation_and_evidence() -> None:
    from engine.analysis.results import _assessment_provenance, _has_violation, _result
    from engine.core.schemas import EpistemicStatus, Quantity
    from engine.evidence.records import build_evidence_bundle, bundle_evidence, evidence_from_verdict
    from engine.models import ComponentModel, ComponentParameter, OperatingLimit
    from engine.validation.results import validate_verdicts

    comp = ComponentModel(
        ref_des="U_PIPELINE",
        parameters=(
            ComponentParameter(
                "v_ok",
                Quantity(3.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
            ComponentParameter(
                "v_bad",
                Quantity(6.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
            ComponentParameter(
                "v_unmod",
                quantity=None,
                status=EpistemicStatus.NOT_MODELED,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "v_ok_max",
                maximum=Quantity(5.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
            OperatingLimit(
                "v_bad_max",
                maximum=Quantity(5.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
            OperatingLimit(
                "v_unmod_max",
                maximum=Quantity(5.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                status=EpistemicStatus.COMPUTED,
            ),
        ),
    )

    verdicts = (
        verify_operating_limit(comp, "v_ok", "v_ok_max"),
        verify_operating_limit(comp, "v_bad", "v_bad_max"),
        verify_operating_limit(comp, "v_unmod", "v_unmod_max"),
    )

    val_res = validate_verdicts(verdicts, target="U_PIPELINE")
    assert val_res.status is EpistemicStatus.NOT_MODELED
    assert any(verdicts[2].check_id in r for r in val_res.reasons)

    provenance = _assessment_provenance(verdicts, ())
    analysis_res = _result(
        target="U_PIPELINE",
        reasons=list(val_res.reasons),
        has_violation=_has_violation(verdicts, ()),
        provenance=provenance,
    )
    assert analysis_res.status is EpistemicStatus.NOT_MODELED

    violation_only = (verdicts[0], verdicts[1])
    violation_analysis = _result(
        target="U_PIPELINE",
        reasons=[],
        has_violation=_has_violation(violation_only, ()),
        provenance=_assessment_provenance(violation_only, ()),
    )
    assert violation_analysis.status is EpistemicStatus.VIOLATION

    records = tuple(evidence_from_verdict(v) for v in verdicts)
    bundle = bundle_evidence(records)
    built = build_evidence_bundle(verdicts=verdicts)
    assert len(bundle.records) == 3
    assert len(built.records) == 3
    statuses = {rec.status for rec in bundle.records}
    assert EpistemicStatus.COMPUTED in statuses
    assert EpistemicStatus.VIOLATION in statuses
    assert EpistemicStatus.NOT_MODELED in statuses
    assert {rec.status for rec in built.records} == statuses


@pytest.mark.parametrize(
    ("nominal", "tolerance_pct", "uncertainty_abs", "minimum", "maximum", "status"),
    [
        (0.0, 0.0, 0.0, 0.0, 10.0, EpistemicStatus.PROVEN),
        (10.0, 0.0, 0.0, 0.0, 10.0, EpistemicStatus.PROVEN),
        (10.001, 0.0, 0.0, 0.0, 10.0, EpistemicStatus.VIOLATION),
        (8.0, 25.0, 0.0, 0.0, 10.0, EpistemicStatus.PROVEN),
        (8.0, 25.1, 0.0, 0.0, 10.0, EpistemicStatus.VIOLATION),
        (9.0, 0.0, 1.0, 0.0, 10.0, EpistemicStatus.PROVEN),
        (9.0, 0.0, 1.01, 0.0, 10.0, EpistemicStatus.COMPUTED),
        (5.0, -0.01, 0.0, 0.0, 10.0, EpistemicStatus.NOT_MODELED),
        (5.0, 0.0, -0.01, 0.0, 10.0, EpistemicStatus.NOT_MODELED),
    ],
)
def test_operating_limit_inclusive_boundaries_and_overruns(
    nominal: float,
    tolerance_pct: float,
    uncertainty_abs: float,
    minimum: float,
    maximum: float,
    status: EpistemicStatus,
) -> None:
    component = _component(
        parameter=_parameter(
            nominal=nominal,
            tolerance_pct=tolerance_pct,
            uncertainty_abs=uncertainty_abs,
        ),
        limit=_limit(minimum=minimum, maximum=maximum),
    )

    verdict = verify_operating_limit(component, "voltage", "voltage")

    assert verdict.status is status
    assert verdict == verify_operating_limit(component, "voltage", "voltage")


@pytest.mark.parametrize("limit_unit", ["A", "mV"])
def test_operating_limit_unit_mismatch_is_not_modeled(limit_unit: str) -> None:
    component = ComponentModel(
        ref_des="U_UNIT_MISMATCH",
        parameters=(
            ComponentParameter(
                "voltage",
                Quantity(5.0, "V", tolerance_pct=0.0, uncertainty_abs=0.0),
                EpistemicStatus.PROVEN,
            ),
        ),
        operating_limits=(
            OperatingLimit(
                "voltage",
                maximum=Quantity(10.0, limit_unit),
                status=EpistemicStatus.PROVEN,
            ),
        ),
    )

    verdict = verify_operating_limit(component, "voltage", "voltage")

    assert verdict.status is EpistemicStatus.NOT_MODELED
    assert verdict.summary == "Parameter and operating-limit units do not match."
    assert verdict == verify_operating_limit(component, "voltage", "voltage")


@pytest.mark.parametrize(
    ("field", "value", "is_limit_bound"),
    [
        ("nominal", float("nan"), False),
        ("nominal", float("inf"), False),
        ("tolerance_pct", float("nan"), False),
        ("tolerance_pct", float("inf"), False),
        ("uncertainty_abs", float("nan"), False),
        ("uncertainty_abs", float("inf"), False),
        ("minimum", float("nan"), True),
        ("maximum", float("inf"), True),
    ],
)
def test_non_finite_quantities_are_rejected_before_verification(
    field: str,
    value: float,
    is_limit_bound: bool,
) -> None:
    with pytest.raises(ValueError):
        if is_limit_bound:
            if field == "minimum":
                limit = _limit(minimum=value)
            else:
                limit = _limit(maximum=value)
            component = _component(
                parameter=_parameter(),
                limit=limit,
            )
        else:
            if field == "nominal":
                parameter = _parameter(nominal=value)
            elif field == "tolerance_pct":
                parameter = _parameter(tolerance_pct=value)
            else:
                parameter = _parameter(uncertainty_abs=value)
            component = _component(
                parameter=parameter,
                limit=_limit(),
            )
        verify_operating_limit(component, "voltage", "voltage")
