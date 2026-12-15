from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

from engine.core.schemas import (
    AuditVerdict,
    EpistemicStatus,
    Quantity,
    canonical_sha256,
)
from engine.models import (
    CapacitorModel,
    ComponentModel,
    ComponentParameter,
    InductorModel,
    ResistorModel,
)

Provenance = tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class SolverResult:
    """Immutable output of a deterministic electrical calculation."""

    solver: str
    target: str
    status: EpistemicStatus
    quantity: Quantity | None
    summary: str
    provenance: Provenance
    limitations: tuple[str, ...] = ()
    result_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        ordered_provenance = tuple(sorted(self.provenance))
        ordered_limitations = tuple(sorted(set(self.limitations)))
        object.__setattr__(self, "provenance", ordered_provenance)
        object.__setattr__(self, "limitations", ordered_limitations)
        object.__setattr__(
            self,
            "result_sha256",
            canonical_sha256(
                {
                    "limitations": ordered_limitations,
                    "provenance": ordered_provenance,
                    "quantity": _quantity_payload(self.quantity),
                    "solver": self.solver,
                    "status": self.status.value,
                    "summary": self.summary,
                    "target": self.target,
                }
            ),
        )

    @property
    def audit_verdict(self) -> AuditVerdict:
        """Return a detached schema verdict without exposing mutable result state."""
        return AuditVerdict(
            check_id=f"{self.solver}:{self.result_sha256}",
            target=self.target,
            status=self.status,
            summary=self.summary,
            provenance={
                "limitations": self.limitations,
                "provenance": self.provenance,
                "quantity": _quantity_payload(self.quantity),
                "result_sha256": self.result_sha256,
                "solver": self.solver,
            },
        )


def solve_resistor_power(
    resistor: ResistorModel,
    current: Quantity,
    current_status: EpistemicStatus = EpistemicStatus.COMPUTED,
) -> SolverResult:
    """Compute ideal resistor dissipation and compare it with its power rating."""
    solver = "resistor-power"
    resistance = resistor.resistance
    rating = next(
        (item for item in resistor.ratings if item.name == "power"),
        None,
    )
    inputs = (
        ("resistance", resistance, "ohm", None),
        ("current", current, "A", current_status),
    )
    missing = _input_problem(inputs)
    if missing is not None:
        return _not_modeled(solver, resistor.ref_des, missing, resistor)
    if rating is None or rating.quantity is None:
        reason = (
            "A modeled power rating is required to assess resistor power."
            if rating is None
            else f"Power rating is NOT_MODELED: {rating.reason}"
        )
        return _not_modeled(solver, resistor.ref_des, reason, resistor)
    if rating.status in (EpistemicStatus.NOT_MODELED, EpistemicStatus.VIOLATION):
        return _not_modeled(
            solver,
            resistor.ref_des,
            f"Power rating is not usable: {rating.reason}",
            resistor,
        )
    rating_quantity = rating.quantity
    if rating_quantity.unit != "W":
        return _not_modeled(
            solver, resistor.ref_des, "Power rating must use unit 'W'.", resistor
        )
    rating_problem = _quantity_problem(rating_quantity, "power rating", positive=True)
    if rating_problem is not None:
        return _not_modeled(solver, resistor.ref_des, rating_problem, resistor)

    resistance_quantity = resistance.quantity
    assert resistance_quantity is not None
    resistance_tolerance = _tolerance_range(resistance_quantity)
    current_tolerance = _tolerance_range(current)
    resistance_uncertainty = _uncertainty_range(resistance_quantity)
    current_uncertainty = _uncertainty_range(current)
    nominal = resistance_quantity.nominal * current.nominal**2
    tolerance_range = _product_ranges(
        resistance_tolerance, _square_range(current_tolerance)
    )
    uncertainty_range = _product_ranges(
        resistance_uncertainty, _square_range(current_uncertainty)
    )
    result_quantity, problem = _derived_quantity(
        nominal, tolerance_range, uncertainty_range, "W"
    )
    if problem is not None:
        return _not_modeled(solver, resistor.ref_des, problem, resistor)
    assert result_quantity is not None

    status = EpistemicStatus.COMPUTED
    summary = "Ideal resistor power was computed and compared with its power rating."
    if tolerance_range[1] > rating_quantity.nominal:
        status = EpistemicStatus.VIOLATION
        summary = "Manufacturing tolerance can exceed the resistor power rating."
    elif uncertainty_range[1] > rating_quantity.nominal:
        summary = (
            "Ideal resistor power was computed; measurement/model uncertainty "
            "overlaps or exceeds the power rating."
        )
    return _computed(
        solver,
        resistor.ref_des,
        result_quantity,
        status,
        summary,
        resistor,
        {
            "current": _quantity_payload(current),
            "power_rating": _quantity_payload(rating_quantity),
            "resistance": _quantity_payload(resistance_quantity),
            "tolerance_range": tolerance_range,
            "uncertainty_range": uncertainty_range,
        },
    )


def solve_rc_time_constant(
    resistor: ResistorModel,
    capacitor: CapacitorModel,
) -> SolverResult:
    """Compute an ideal RC time constant with separate tolerance/uncertainty."""
    solver = "rc-time-constant"
    inputs = (
        ("resistance", resistor.resistance, "ohm", None),
        ("capacitance", capacitor.capacitance, "F", None),
    )
    missing = _input_problem(inputs)
    if missing is not None:
        target = f"{resistor.ref_des}/{capacitor.ref_des}"
        return _not_modeled(solver, target, missing, resistor, capacitor)
    resistance = resistor.resistance.quantity
    capacitance = capacitor.capacitance.quantity
    assert resistance is not None and capacitance is not None
    tolerance_range = _product_ranges(
        _tolerance_range(resistance), _tolerance_range(capacitance)
    )
    uncertainty_range = _product_ranges(
        _uncertainty_range(resistance), _uncertainty_range(capacitance)
    )
    result_quantity, problem = _derived_quantity(
        resistance.nominal * capacitance.nominal,
        tolerance_range,
        uncertainty_range,
        "s",
    )
    if problem is not None:
        target = f"{resistor.ref_des}/{capacitor.ref_des}"
        return _not_modeled(
            solver, target, problem, resistor, capacitor
        )
    assert result_quantity is not None
    return _computed(
        solver,
        f"{resistor.ref_des}/{capacitor.ref_des}",
        result_quantity,
        EpistemicStatus.COMPUTED,
        "Ideal RC time constant was computed.",
        resistor,
        {
            "capacitance": _quantity_payload(capacitance),
            "resistance": _quantity_payload(resistance),
            "tolerance_range": tolerance_range,
            "uncertainty_range": uncertainty_range,
        },
        capacitor,
    )


def solve_inductor_energy(
    inductor: InductorModel,
    current: Quantity,
    current_status: EpistemicStatus = EpistemicStatus.COMPUTED,
) -> SolverResult:
    """Compute ideal inductor energy with separate tolerance/uncertainty."""
    solver = "inductor-energy"
    inputs = (
        ("inductance", inductor.inductance, "H", None),
        ("current", current, "A", current_status),
    )
    missing = _input_problem(inputs)
    if missing is not None:
        return _not_modeled(solver, inductor.ref_des, missing, inductor)
    inductance = inductor.inductance.quantity
    assert inductance is not None
    tolerance_range = _scale_range(
        _product_ranges(
            _tolerance_range(inductance), _square_range(_tolerance_range(current))
        ),
        0.5,
    )
    uncertainty_range = _scale_range(
        _product_ranges(
            _uncertainty_range(inductance),
            _square_range(_uncertainty_range(current)),
        ),
        0.5,
    )
    result_quantity, problem = _derived_quantity(
        0.5 * inductance.nominal * current.nominal**2,
        tolerance_range,
        uncertainty_range,
        "J",
    )
    if problem is not None:
        return _not_modeled(solver, inductor.ref_des, problem, inductor)
    assert result_quantity is not None
    return _computed(
        solver,
        inductor.ref_des,
        result_quantity,
        EpistemicStatus.COMPUTED,
        "Ideal inductor energy was computed.",
        inductor,
        {
            "current": _quantity_payload(current),
            "inductance": _quantity_payload(inductance),
            "tolerance_range": tolerance_range,
            "uncertainty_range": uncertainty_range,
        },
    )


def _input_problem(
    inputs: tuple[
        tuple[str, ComponentParameter | Quantity, str, EpistemicStatus | None], ...
    ],
) -> str | None:
    for name, value, expected_unit, explicit_status in inputs:
        if isinstance(value, ComponentParameter):
            quantity = value.quantity
            status = value.status
            reason = value.reason
        else:
            quantity = value
            reason = "The supplied quantity is not modeled."
            if explicit_status is None:
                return f"Required input {name!r} has no epistemic status."
            status = explicit_status
        if quantity is None or status is EpistemicStatus.NOT_MODELED:
            return f"Required input {name!r} is NOT_MODELED: {reason}"
        if status is EpistemicStatus.VIOLATION:
            return f"Required input {name!r} has VIOLATION status."
        if quantity.unit != expected_unit:
            return (
                f"Required input {name!r} must use unit {expected_unit!r}; "
                f"received {quantity.unit!r}."
            )
        problem = _quantity_problem(
            quantity,
            name,
            positive=name in ("resistance", "capacitance", "inductance"),
        )
        if problem is not None:
            return problem
    return None


def _quantity_problem(
    quantity: Quantity,
    name: str,
    *,
    positive: bool = False,
) -> str | None:
    values = (quantity.nominal, quantity.tolerance_pct, quantity.uncertainty_abs)
    if not isfinite(quantity.nominal):
        return f"{name.capitalize()} nominal value must be finite."
    if quantity.tolerance_pct is None or quantity.uncertainty_abs is None:
        missing = [
            field_name
            for field_name, value in (
                ("tolerance_pct", quantity.tolerance_pct),
                ("uncertainty_abs", quantity.uncertainty_abs),
            )
            if value is None
        ]
        return (
            f"{name.capitalize()} requires separately specified "
            + ", ".join(missing)
            + "."
        )
    if not all(value is not None and isfinite(value) for value in values):
        return f"{name.capitalize()} tolerance and uncertainty must be finite."
    if quantity.tolerance_pct < 0 or quantity.uncertainty_abs < 0:
        return f"{name.capitalize()} tolerance and uncertainty cannot be negative."
    if positive and quantity.nominal <= 0:
        return f"{name.capitalize()} must be greater than zero."
    if positive and quantity.nominal * (1 - quantity.tolerance_pct / 100) < 0:
        return f"{name.capitalize()} tolerance range cannot include negative values."
    if positive and quantity.nominal - quantity.uncertainty_abs < 0:
        return f"{name.capitalize()} uncertainty range cannot include negative values."
    return None


def _tolerance_range(quantity: Quantity) -> tuple[float, float]:
    assert quantity.tolerance_pct is not None
    delta = abs(quantity.nominal) * quantity.tolerance_pct / 100
    return (quantity.nominal - delta, quantity.nominal + delta)


def _uncertainty_range(quantity: Quantity) -> tuple[float, float]:
    assert quantity.uncertainty_abs is not None
    return (
        quantity.nominal - quantity.uncertainty_abs,
        quantity.nominal + quantity.uncertainty_abs,
    )


def _square_range(bounds: tuple[float, float]) -> tuple[float, float]:
    lower, upper = bounds
    if lower <= 0 <= upper:
        return (0.0, max(lower**2, upper**2))
    return (min(lower**2, upper**2), max(lower**2, upper**2))


def _product_ranges(
    left: tuple[float, float],
    right: tuple[float, float],
) -> tuple[float, float]:
    products = (
        left[0] * right[0],
        left[0] * right[1],
        left[1] * right[0],
        left[1] * right[1],
    )
    return (min(products), max(products))


def _scale_range(
    bounds: tuple[float, float],
    factor: float,
) -> tuple[float, float]:
    return (bounds[0] * factor, bounds[1] * factor)


def _derived_quantity(
    nominal: float,
    tolerance_range: tuple[float, float],
    uncertainty_range: tuple[float, float],
    unit: str,
) -> tuple[Quantity | None, str | None]:
    if not all(
        isfinite(value)
        for value in (nominal, *tolerance_range, *uncertainty_range)
    ):
        return None, "Calculated values and propagated ranges must be finite."
    if nominal == 0:
        if tolerance_range != (0.0, 0.0):
            return (
                None,
                "A percentage tolerance cannot represent a nonzero range around "
                "a zero nominal result.",
            )
        tolerance_pct = 0.0
    else:
        tolerance_pct = max(
            abs(tolerance_range[0] - nominal),
            abs(tolerance_range[1] - nominal),
        ) / abs(nominal) * 100
    uncertainty_abs = max(
        abs(uncertainty_range[0] - nominal),
        abs(uncertainty_range[1] - nominal),
    )
    return (
        Quantity(
            nominal=nominal,
            unit=unit,
            tolerance_pct=tolerance_pct,
            uncertainty_abs=uncertainty_abs,
        ),
        None,
    )


def _not_modeled(
    solver: str,
    target: str,
    reason: str,
    *components: ComponentModel,
) -> SolverResult:
    return SolverResult(
        solver=solver,
        target=target,
        status=EpistemicStatus.NOT_MODELED,
        quantity=None,
        summary=reason,
        provenance=_provenance(components, {"reason": reason}),
        limitations=_limitations(components),
    )


def _computed(
    solver: str,
    target: str,
    quantity: Quantity,
    status: EpistemicStatus,
    summary: str,
    component: ComponentModel,
    values: dict[str, object],
    second_component: ComponentModel | None = None,
) -> SolverResult:
    components = (
        (component,)
        if second_component is None
        else (component, second_component)
    )
    return SolverResult(
        solver=solver,
        target=target,
        status=status,
        quantity=quantity,
        summary=summary,
        provenance=_provenance(components, values),
        limitations=_limitations(components),
    )


def _provenance(
    components: tuple[ComponentModel, ...],
    values: dict[str, object],
) -> Provenance:
    payload: dict[str, object] = {
        "component_model_sha256": tuple(
            sorted(component.model_sha256 for component in components)
        ),
        **values,
    }
    return tuple(
        (key, canonical_sha256({"value": payload[key]}))
        for key in sorted(payload)
    )


def _limitations(components: tuple[ComponentModel, ...]) -> tuple[str, ...]:
    return tuple(
        sorted(
            f"{component.ref_des}: {effect.name}: {effect.reason}"
            for component in components
            for effect in component.unmodeled_effects
        )
    )


def _quantity_payload(
    quantity: Quantity | None,
) -> dict[str, float | str | None] | None:
    if quantity is None:
        return None
    return {
        "nominal": quantity.nominal,
        "tolerance_pct": quantity.tolerance_pct,
        "uncertainty_abs": quantity.uncertainty_abs,
        "unit": quantity.unit,
    }


def _quotient_ranges(
    numerator: tuple[float, float],
    denominator: tuple[float, float],
) -> tuple[float, float] | None:
    if denominator[0] <= 0.0 or denominator[1] <= 0.0:
        return None
    quotients = (
        numerator[0] / denominator[0],
        numerator[0] / denominator[1],
        numerator[1] / denominator[0],
        numerator[1] / denominator[1],
    )
    return (min(quotients), max(quotients))


def solve_ohm_current(
    resistor: ResistorModel,
    voltage: Quantity,
    *,
    voltage_status: EpistemicStatus = EpistemicStatus.COMPUTED,
) -> SolverResult:
    """Compute ideal DC current I = V / R with separate tolerance/uncertainty."""
    solver = "ohm-current"
    resistance = resistor.resistance
    inputs = (
        ("resistance", resistance, "ohm", None),
        ("voltage", voltage, "V", voltage_status),
    )
    missing = _input_problem(inputs)
    if missing is not None:
        return _not_modeled(solver, resistor.ref_des, missing, resistor)

    resistance_q = resistance.quantity
    assert resistance_q is not None

    tol_range = _quotient_ranges(
        _tolerance_range(voltage),
        _tolerance_range(resistance_q),
    )
    unc_range = _quotient_ranges(
        _uncertainty_range(voltage),
        _uncertainty_range(resistance_q),
    )
    if tol_range is None or unc_range is None:
        return _not_modeled(
            solver,
            resistor.ref_des,
            "Resistance tolerance or uncertainty range must remain positive for I = V / R.",
            resistor,
        )

    nominal = voltage.nominal / resistance_q.nominal
    result_quantity, problem = _derived_quantity(
        nominal,
        tol_range,
        unc_range,
        "A",
    )
    if problem is not None:
        return _not_modeled(solver, resistor.ref_des, problem, resistor)

    assert result_quantity is not None
    return _computed(
        solver,
        resistor.ref_des,
        result_quantity,
        EpistemicStatus.COMPUTED,
        "Ideal DC current I = V / R was computed.",
        resistor,
        {
            "resistance": _quantity_payload(resistance_q),
            "tolerance_range": tol_range,
            "uncertainty_range": unc_range,
            "voltage": _quantity_payload(voltage),
        },
    )


def solve_ohm_voltage(
    resistor: ResistorModel,
    current: Quantity,
    *,
    current_status: EpistemicStatus = EpistemicStatus.COMPUTED,
) -> SolverResult:
    """Compute ideal DC voltage V = I * R with separate tolerance/uncertainty."""
    solver = "ohm-voltage"
    resistance = resistor.resistance
    inputs = (
        ("resistance", resistance, "ohm", None),
        ("current", current, "A", current_status),
    )
    missing = _input_problem(inputs)
    if missing is not None:
        return _not_modeled(solver, resistor.ref_des, missing, resistor)

    resistance_q = resistance.quantity
    assert resistance_q is not None

    r_tol_lo, r_tol_hi = _tolerance_range(resistance_q)
    i_tol_lo, i_tol_hi = _tolerance_range(current)
    tol_prods = (
        r_tol_lo * i_tol_lo,
        r_tol_lo * i_tol_hi,
        r_tol_hi * i_tol_lo,
        r_tol_hi * i_tol_hi,
    )
    tol_range = (min(tol_prods), max(tol_prods))

    r_unc_lo, r_unc_hi = _uncertainty_range(resistance_q)
    i_unc_lo, i_unc_hi = _uncertainty_range(current)
    unc_prods = (
        r_unc_lo * i_unc_lo,
        r_unc_lo * i_unc_hi,
        r_unc_hi * i_unc_lo,
        r_unc_hi * i_unc_hi,
    )
    unc_range = (min(unc_prods), max(unc_prods))

    nominal = current.nominal * resistance_q.nominal
    result_quantity, problem = _derived_quantity(
        nominal,
        tol_range,
        unc_range,
        "V",
    )
    if problem is not None:
        return _not_modeled(solver, resistor.ref_des, problem, resistor)

    assert result_quantity is not None
    return _computed(
        solver,
        resistor.ref_des,
        result_quantity,
        EpistemicStatus.COMPUTED,
        "Ideal DC voltage V = I * R was computed.",
        resistor,
        {
            "current": _quantity_payload(current),
            "resistance": _quantity_payload(resistance_q),
            "tolerance_range": tol_range,
            "uncertainty_range": unc_range,
        },
    )


def solve_ohm_resistance(
    voltage: Quantity,
    current: Quantity,
    *,
    ref_des: str = "R_calc",
    voltage_status: EpistemicStatus = EpistemicStatus.COMPUTED,
    current_status: EpistemicStatus = EpistemicStatus.COMPUTED,
) -> SolverResult:
    """Compute ideal DC resistance R = V / I with separate tolerance/uncertainty."""
    solver = "ohm-resistance"
    model = ResistorModel(ref_des=ref_des)
    inputs = (
        ("voltage", voltage, "V", voltage_status),
        ("current", current, "A", current_status),
    )
    missing = _input_problem(inputs)
    if missing is not None:
        return _not_modeled(solver, ref_des, missing, model)

    tol_range = _quotient_ranges(
        _tolerance_range(voltage),
        _tolerance_range(current),
    )
    unc_range = _quotient_ranges(
        _uncertainty_range(voltage),
        _uncertainty_range(current),
    )
    if tol_range is None or unc_range is None:
        return _not_modeled(
            solver,
            ref_des,
            "Current tolerance or uncertainty range must remain positive for R = V / I.",
            model,
        )

    nominal = voltage.nominal / current.nominal
    result_quantity, problem = _derived_quantity(
        nominal,
        tol_range,
        unc_range,
        "ohm",
    )
    if problem is not None:
        return _not_modeled(solver, ref_des, problem, model)

    assert result_quantity is not None
    return _computed(
        solver,
        ref_des,
        result_quantity,
        EpistemicStatus.COMPUTED,
        "Ideal DC resistance R = V / I was computed.",
        model,
        {
            "current": _quantity_payload(current),
            "tolerance_range": tol_range,
            "uncertainty_range": unc_range,
            "voltage": _quantity_payload(voltage),
        },
    )


def _validate_resistors(
    resistors: tuple[ResistorModel, ...],
    solver: str,
    network_ref: str,
) -> tuple[list[Quantity], SolverResult | None]:
    """Validate a non-empty sequence of resistors with modeled resistance in ohms."""
    if not resistors:
        placeholder = ResistorModel(ref_des=network_ref)
        return [], _not_modeled(
            solver,
            network_ref,
            "At least one resistor is required for equivalent resistance.",
            placeholder,
        )

    quantities: list[Quantity] = []
    for resistor in resistors:
        problem = _input_problem((("resistance", resistor.resistance, "ohm", None),))
        if problem is not None:
            return [], _not_modeled(solver, resistor.ref_des, problem, resistor)
        assert resistor.resistance.quantity is not None
        quantities.append(resistor.resistance.quantity)

    return quantities, None


def solve_series_resistance(
    resistors: tuple[ResistorModel, ...],
    *,
    ref_des: str = "R_series",
) -> SolverResult:
    """Compute series equivalent resistance R_eq = sum(R_k) with range bounds."""
    solver = "series-resistance"
    quantities, err = _validate_resistors(resistors, solver, ref_des)
    if err is not None:
        return err

    tol_lo = sum(_tolerance_range(q)[0] for q in quantities)
    tol_hi = sum(_tolerance_range(q)[1] for q in quantities)
    unc_lo = sum(_uncertainty_range(q)[0] for q in quantities)
    unc_hi = sum(_uncertainty_range(q)[1] for q in quantities)
    nominal = sum(q.nominal for q in quantities)

    result_quantity, problem = _derived_quantity(
        nominal,
        (tol_lo, tol_hi),
        (unc_lo, unc_hi),
        "ohm",
    )
    anchor = resistors[0]
    if problem is not None:
        return _not_modeled(solver, ref_des, problem, anchor)

    assert result_quantity is not None
    return _computed(
        solver,
        ref_des,
        result_quantity,
        EpistemicStatus.COMPUTED,
        "Series equivalent resistance R_eq = sum(R_k) was computed.",
        anchor,
        {
            "ref_des_list": [r.ref_des for r in resistors],
            "resistors": [_quantity_payload(q) for q in quantities],
            "tolerance_range": (tol_lo, tol_hi),
            "uncertainty_range": (unc_lo, unc_hi),
        },
    )


def solve_parallel_resistance(
    resistors: tuple[ResistorModel, ...],
    *,
    ref_des: str = "R_parallel",
) -> SolverResult:
    """Compute parallel equivalent resistance R_eq = (sum(1 / R_k))^(-1)."""
    solver = "parallel-resistance"
    quantities, err = _validate_resistors(resistors, solver, ref_des)
    if err is not None:
        return err

    anchor = resistors[0]
    tol_inv_sum = 0.0
    unc_inv_sum = 0.0

    for q in quantities:
        t_lo, t_hi = _tolerance_range(q)
        u_lo, u_hi = _uncertainty_range(q)
        if t_lo <= 0.0 or t_hi <= 0.0 or u_lo <= 0.0 or u_hi <= 0.0:
            return _not_modeled(
                solver,
                ref_des,
                "Resistor tolerance and uncertainty bounds must remain positive for parallel resistance.",
                anchor,
            )
        tol_inv_sum += 1.0 / q.nominal if False else 0.0
        # For positive intervals [a, b], reciprocal interval is [1/b, 1/a].
        # Sum of reciprocal intervals is [sum(1/hi), sum(1/lo)], inverted -> [1/sum(1/lo), 1/sum(1/hi)].

    tol_lo = 1.0 / sum(1.0 / _tolerance_range(q)[0] for q in quantities)
    tol_hi = 1.0 / sum(1.0 / _tolerance_range(q)[1] for q in quantities)
    unc_lo = 1.0 / sum(1.0 / _uncertainty_range(q)[0] for q in quantities)
    unc_hi = 1.0 / sum(1.0 / _uncertainty_range(q)[1] for q in quantities)
    nominal = 1.0 / sum(1.0 / q.nominal for q in quantities)

    result_quantity, problem = _derived_quantity(
        nominal,
        (tol_lo, tol_hi),
        (unc_lo, unc_hi),
        "ohm",
    )
    if problem is not None:
        return _not_modeled(solver, ref_des, problem, anchor)

    assert result_quantity is not None
    return _computed(
        solver,
        ref_des,
        result_quantity,
        EpistemicStatus.COMPUTED,
        "Parallel equivalent resistance R_eq = (sum(1 / R_k))^(-1) was computed.",
        anchor,
        {
            "ref_des_list": [r.ref_des for r in resistors],
            "resistors": [_quantity_payload(q) for q in quantities],
            "tolerance_range": (tol_lo, tol_hi),
            "uncertainty_range": (unc_lo, unc_hi),
        },
    )
