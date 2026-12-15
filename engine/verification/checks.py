from __future__ import annotations

from math import isfinite
from typing import Any

from engine.core.schemas import (
    AuditVerdict,
    EpistemicStatus,
    Quantity,
    canonical_sha256,
)
from engine.models import ComponentModel, ComponentParameter, OperatingLimit


def verify_operating_limit(
    component: ComponentModel,
    parameter_name: str,
    limit_name: str,
) -> AuditVerdict:
    """Verify a modeled parameter against an explicitly named operating limit."""
    parameter = next(
        (item for item in component.parameters if item.name == parameter_name),
        None,
    )
    limit = next(
        (item for item in component.operating_limits if item.name == limit_name),
        None,
    )
    provenance: dict[str, Any] = {
        "component_model_sha256": component.model_sha256,
        "limit_name": limit_name,
        "parameter_name": parameter_name,
        "rule": "parameter_within_operating_limit",
    }

    if parameter is None:
        return _verdict(
            component.ref_des,
            EpistemicStatus.NOT_MODELED,
            f"Parameter {parameter_name!r} is not modeled on {component.ref_des}.",
            provenance,
        )
    if limit is None:
        provenance["parameter"] = _parameter_payload(parameter)
        return _verdict(
            component.ref_des,
            EpistemicStatus.NOT_MODELED,
            f"Operating limit {limit_name!r} is not provided for {component.ref_des}.",
            provenance,
        )

    provenance["parameter"] = _parameter_payload(parameter)
    provenance["operating_limit"] = _limit_payload(limit)
    if parameter.status is EpistemicStatus.NOT_MODELED or parameter.quantity is None:
        return _verdict(
            component.ref_des,
            EpistemicStatus.NOT_MODELED,
            f"Parameter {parameter_name!r} is NOT_MODELED: {parameter.reason}",
            provenance,
        )
    if limit.status is EpistemicStatus.NOT_MODELED:
        return _verdict(
            component.ref_des,
            EpistemicStatus.NOT_MODELED,
            f"Operating limit {limit_name!r} is NOT_MODELED: {limit.reason}",
            provenance,
        )
    if (
        parameter.status is EpistemicStatus.VIOLATION
        or limit.status is EpistemicStatus.VIOLATION
    ):
        return _verdict(
            component.ref_des,
            EpistemicStatus.VIOLATION,
            "The parameter or operating limit already has VIOLATION status.",
            provenance,
        )
    if limit.minimum is None and limit.maximum is None:
        return _verdict(
            component.ref_des,
            EpistemicStatus.NOT_MODELED,
            f"Operating limit {limit_name!r} has no modeled bounds.",
            provenance,
        )

    quantity = parameter.quantity
    bounds = tuple(
        bound
        for bound in (limit.minimum, limit.maximum)
        if bound is not None
    )
    if any(bound.unit != quantity.unit for bound in bounds):
        return _verdict(
            component.ref_des,
            EpistemicStatus.NOT_MODELED,
            "Parameter and operating-limit units do not match.",
            provenance,
        )
    if any(
        bound.tolerance_pct not in (None, 0)
        or bound.uncertainty_abs not in (None, 0)
        for bound in bounds
    ):
        return _verdict(
            component.ref_des,
            EpistemicStatus.NOT_MODELED,
            "Nonzero tolerance or measurement/model uncertainty on operating-limit "
            "bounds is not modeled by this check.",
            provenance,
        )
    if (
        quantity.tolerance_pct is None
        or quantity.uncertainty_abs is None
    ):
        missing_fields = [
            field_name
            for field_name, value in (
                ("tolerance_pct", quantity.tolerance_pct),
                ("uncertainty_abs", quantity.uncertainty_abs),
            )
            if value is None
        ]
        provenance["missing_quantity_fields"] = sorted(missing_fields)
        return _verdict(
            component.ref_des,
            EpistemicStatus.NOT_MODELED,
            "Manufacturing tolerance and measurement/model uncertainty must be "
            "specified independently; missing "
            + ", ".join(sorted(missing_fields))
            + ".",
            provenance,
        )

    numeric_values = [
        quantity.nominal,
        quantity.tolerance_pct,
        quantity.uncertainty_abs,
        *(bound.nominal for bound in bounds),
    ]
    if not all(isfinite(value) for value in numeric_values):
        return _verdict(
            component.ref_des,
            EpistemicStatus.NOT_MODELED,
            "Parameter or operating-limit values must be finite.",
            provenance,
        )
    if quantity.tolerance_pct < 0 or quantity.uncertainty_abs < 0:
        return _verdict(
            component.ref_des,
            EpistemicStatus.NOT_MODELED,
            "Manufacturing tolerance and measurement/model uncertainty cannot be negative.",
            provenance,
        )

    tolerance_delta = abs(quantity.nominal) * quantity.tolerance_pct / 100
    tolerance_range = (
        quantity.nominal - tolerance_delta,
        quantity.nominal + tolerance_delta,
    )
    uncertainty_range = (
        quantity.nominal - quantity.uncertainty_abs,
        quantity.nominal + quantity.uncertainty_abs,
    )
    provenance["manufacturing_tolerance_range"] = tolerance_range
    provenance["measurement_model_uncertainty_range"] = uncertainty_range

    if not _range_within_limit(quantity.nominal, quantity.nominal, limit):
        return _verdict(
            component.ref_des,
            EpistemicStatus.VIOLATION,
            f"Parameter {parameter_name!r} nominal value is outside operating limit "
            f"{limit_name!r}.",
            provenance,
        )
    if not _range_within_limit(*tolerance_range, limit):
        return _verdict(
            component.ref_des,
            EpistemicStatus.VIOLATION,
            f"Manufacturing tolerance for parameter {parameter_name!r} extends "
            f"outside operating limit {limit_name!r}.",
            provenance,
        )
    if not _range_within_limit(*uncertainty_range, limit):
        return _verdict(
            component.ref_des,
            EpistemicStatus.COMPUTED,
            f"Measurement/model uncertainty for parameter {parameter_name!r} "
            f"overlaps or exceeds operating limit {limit_name!r}; conformance "
            "cannot be established.",
            provenance,
        )

    status = (
        EpistemicStatus.PROVEN
        if parameter.status is EpistemicStatus.PROVEN
        and limit.status is EpistemicStatus.PROVEN
        else EpistemicStatus.COMPUTED
    )
    return _verdict(
        component.ref_des,
        status,
        f"Parameter {parameter_name!r} is within operating limit {limit_name!r}; "
        "manufacturing tolerance and measurement/model uncertainty were checked "
        "separately.",
        provenance,
    )


def verify_component_operating_limits(
    component: ComponentModel,
) -> tuple[AuditVerdict, ...]:
    """Verify each declared operating limit against a same-named parameter."""
    if not component.operating_limits:
        return (
            _verdict(
                component.ref_des,
                EpistemicStatus.NOT_MODELED,
                "No operating limits are declared for this component.",
                {
                    "component_model_sha256": component.model_sha256,
                    "rule": "component_operating_limits",
                },
            ),
        )
    return tuple(
        verify_operating_limit(component, limit.name, limit.name)
        for limit in sorted(component.operating_limits, key=lambda item: item.name)
    )


def _range_within_limit(
    lower: float,
    upper: float,
    limit: OperatingLimit,
) -> bool:
    if limit.minimum is not None and lower < limit.minimum.nominal:
        return False
    if limit.maximum is not None and upper > limit.maximum.nominal:
        return False
    return True


def _parameter_payload(parameter: ComponentParameter) -> dict[str, Any]:
    return {
        "metadata": parameter.metadata,
        "name": parameter.name,
        "quantity": _quantity_payload(parameter.quantity),
        "reason": parameter.reason,
        "status": parameter.status.value,
    }


def _limit_payload(limit: OperatingLimit) -> dict[str, Any]:
    return {
        "maximum": _quantity_payload(limit.maximum),
        "metadata": limit.metadata,
        "minimum": _quantity_payload(limit.minimum),
        "name": limit.name,
        "reason": limit.reason,
        "status": limit.status.value,
    }


def _quantity_payload(quantity: Quantity | None) -> dict[str, float | str | None] | None:
    if quantity is None:
        return None
    return {
        "nominal": quantity.nominal,
        "tolerance_pct": quantity.tolerance_pct,
        "uncertainty_abs": quantity.uncertainty_abs,
        "unit": quantity.unit,
    }


def _verdict(
    target: str,
    status: EpistemicStatus,
    summary: str,
    provenance: dict[str, Any],
) -> AuditVerdict:
    ordered_provenance = _sort_provenance(provenance)
    verdict_id = canonical_sha256(
        {
            "provenance": ordered_provenance,
            "status": status.value,
            "summary": summary,
            "target": target,
        }
    )
    return AuditVerdict(
        check_id=f"operating-limit:{verdict_id}",
        target=target,
        status=status,
        summary=summary,
        provenance=ordered_provenance,
    )


def _sort_provenance(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sort_provenance(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return tuple(_sort_provenance(item) for item in value)
    return value
