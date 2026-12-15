from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar, Protocol, TypeVar

from engine.core.schemas import EpistemicStatus, Quantity, canonical_sha256

Metadata = tuple[tuple[str, str], ...]


class _NamedItem(Protocol):
    @property
    def name(self) -> str: ...


_T = TypeVar("_T", bound=_NamedItem)


@dataclass(frozen=True)
class ComponentParameter:
    name: str
    quantity: Quantity | None = None
    status: EpistemicStatus = EpistemicStatus.NOT_MODELED
    reason: str = "Parameter value was not provided."
    metadata: Metadata = ()

    def __post_init__(self) -> None:
        _validate_value(self.quantity, self.status, self.reason)
        object.__setattr__(self, "name", _normalize_name(self.name))
        object.__setattr__(self, "metadata", _normalize_metadata(self.metadata))


@dataclass(frozen=True)
class ComponentRating:
    name: str
    quantity: Quantity | None = None
    status: EpistemicStatus = EpistemicStatus.NOT_MODELED
    reason: str = "Datasheet rating was not provided."
    metadata: Metadata = ()

    def __post_init__(self) -> None:
        _validate_value(self.quantity, self.status, self.reason)
        object.__setattr__(self, "name", _normalize_name(self.name))
        object.__setattr__(self, "metadata", _normalize_metadata(self.metadata))


@dataclass(frozen=True)
class OperatingLimit:
    name: str
    minimum: Quantity | None = None
    maximum: Quantity | None = None
    status: EpistemicStatus = EpistemicStatus.NOT_MODELED
    reason: str = "Operating limit was not provided."
    metadata: Metadata = ()

    def __post_init__(self) -> None:
        if self.minimum is None and self.maximum is None:
            if self.status is not EpistemicStatus.NOT_MODELED:
                raise ValueError("An operating limit without bounds must be NOT_MODELED")
        elif self.status is EpistemicStatus.NOT_MODELED:
            raise ValueError("An operating limit with bounds cannot be NOT_MODELED")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum.unit != self.maximum.unit
        ):
            raise ValueError("Operating limit bounds must use the same unit")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum.nominal > self.maximum.nominal
        ):
            raise ValueError("Operating limit minimum cannot exceed its maximum")
        object.__setattr__(self, "name", _normalize_name(self.name))
        object.__setattr__(self, "metadata", _normalize_metadata(self.metadata))
        _validate_reason(self.reason)


@dataclass(frozen=True)
class UnmodeledEffect:
    name: str
    reason: str
    metadata: Metadata = ()
    status: ClassVar[EpistemicStatus] = EpistemicStatus.NOT_MODELED

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _normalize_name(self.name))
        object.__setattr__(self, "metadata", _normalize_metadata(self.metadata))
        _validate_reason(self.reason)


@dataclass(frozen=True)
class ComponentModel:
    ref_des: str
    parameters: tuple[ComponentParameter, ...] = ()
    ratings: tuple[ComponentRating, ...] = ()
    operating_limits: tuple[OperatingLimit, ...] = ()
    unmodeled_effects: tuple[UnmodeledEffect, ...] = ()
    datasheet_status: EpistemicStatus = EpistemicStatus.NOT_MODELED
    datasheet_reason: str = "Datasheet ratings were not provided."
    model_sha256: str = field(init=False)

    component_kind: ClassVar[str] = "component"
    required_parameter_names: ClassVar[tuple[str, ...]] = ()

    def __post_init__(self) -> None:
        ref_des = self.ref_des.strip()
        if not ref_des:
            raise ValueError("Component reference designator cannot be empty")

        parameters = _normalize_named_items(
            self.parameters,
            self.required_parameter_names,
            ComponentParameter,
        )
        ratings = _normalize_named_items(self.ratings, (), ComponentRating)
        operating_limits = _normalize_named_items(
            self.operating_limits, (), OperatingLimit
        )
        effects = self.unmodeled_effects or (
            UnmodeledEffect(
                name="unmodeled_physics",
                reason=(
                    "Physical effects not represented by the declared parameters, "
                    "ratings, or operating limits are not modeled."
                ),
            ),
        )
        effects = tuple(sorted(effects, key=lambda item: item.name))
        if len({item.name for item in effects}) != len(effects):
            raise ValueError("Unmodeled effect names must be unique")
        _validate_reason(self.datasheet_reason)
        if self.datasheet_status is EpistemicStatus.NOT_MODELED and any(
            item.quantity is not None for item in ratings
        ):
            raise ValueError(
                "Modeled ratings require an explicit non-NOT_MODELED datasheet status"
            )

        object.__setattr__(self, "ref_des", ref_des)
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "ratings", ratings)
        object.__setattr__(self, "operating_limits", operating_limits)
        object.__setattr__(self, "unmodeled_effects", effects)
        object.__setattr__(
            self,
            "model_sha256",
            canonical_sha256(
                self._canonical_payload(parameters, ratings, operating_limits, effects)
            ),
        )

    def _canonical_payload(
        self,
        parameters: tuple[ComponentParameter, ...],
        ratings: tuple[ComponentRating, ...],
        operating_limits: tuple[OperatingLimit, ...],
        effects: tuple[UnmodeledEffect, ...],
    ) -> dict[str, object]:
        return {
            "ref_des": self.ref_des.strip(),
            "kind": self.component_kind,
            "parameters": [_value_payload(item) for item in parameters],
            "ratings": [_value_payload(item) for item in ratings],
            "operating_limits": [
                {
                    "name": item.name,
                    "minimum": _quantity_payload(item.minimum),
                    "maximum": _quantity_payload(item.maximum),
                    "status": item.status.value,
                    "reason": item.reason,
                    "metadata": item.metadata,
                }
                for item in operating_limits
            ],
            "unmodeled_effects": [
                {
                    "name": item.name,
                    "status": item.status.value,
                    "reason": item.reason,
                    "metadata": item.metadata,
                }
                for item in effects
            ],
            "datasheet_status": self.datasheet_status.value,
            "datasheet_reason": self.datasheet_reason,
        }

    def parameter(self, name: str) -> ComponentParameter:
        for item in self.parameters:
            if item.name == name:
                return item
        raise KeyError(name)


@dataclass(frozen=True)
class ResistorModel(ComponentModel):
    component_kind: ClassVar[str] = "resistor"
    required_parameter_names: ClassVar[tuple[str, ...]] = ("resistance",)

    @property
    def resistance(self) -> ComponentParameter:
        return self.parameter("resistance")


@dataclass(frozen=True)
class CapacitorModel(ComponentModel):
    component_kind: ClassVar[str] = "capacitor"
    required_parameter_names: ClassVar[tuple[str, ...]] = ("capacitance",)

    @property
    def capacitance(self) -> ComponentParameter:
        return self.parameter("capacitance")


@dataclass(frozen=True)
class InductorModel(ComponentModel):
    component_kind: ClassVar[str] = "inductor"
    required_parameter_names: ClassVar[tuple[str, ...]] = ("inductance",)

    @property
    def inductance(self) -> ComponentParameter:
        return self.parameter("inductance")


def _validate_value(
    quantity: Quantity | None,
    status: EpistemicStatus,
    reason: str,
) -> None:
    if quantity is None and status is not EpistemicStatus.NOT_MODELED:
        raise ValueError("A missing quantity must have NOT_MODELED status")
    if quantity is not None and status is EpistemicStatus.NOT_MODELED:
        raise ValueError("A modeled quantity cannot have NOT_MODELED status")
    _validate_reason(reason)


def _validate_reason(reason: str) -> None:
    if not reason.strip():
        raise ValueError("A clear reason is required")


def _normalize_name(name: str) -> str:
    normalized = name.strip()
    if not normalized:
        raise ValueError("Component entry names must be non-empty")
    return normalized


def _normalize_metadata(metadata: Metadata) -> Metadata:
    normalized = tuple(sorted((key.strip(), value) for key, value in metadata))
    if len({key for key, _ in normalized}) != len(normalized):
        raise ValueError("Metadata keys must be unique after normalization")
    return normalized


def _normalize_named_items(
    items: tuple[_T, ...],
    required_names: tuple[str, ...],
    factory: Callable[[str], _T],
) -> tuple[_T, ...]:
    by_name: dict[str, _T] = {}
    for item in items:
        name = item.name.strip()
        if not name or name in by_name:
            raise ValueError("Component entry names must be non-empty and unique")
        by_name[name] = item

    for name in required_names:
        by_name.setdefault(name, factory(name))
    return tuple(by_name[name] for name in sorted(by_name))


def _quantity_payload(quantity: Quantity | None) -> dict[str, float | str | None] | None:
    if quantity is None:
        return None
    return {
        "nominal": quantity.nominal,
        "unit": quantity.unit,
        "tolerance_pct": quantity.tolerance_pct,
        "uncertainty_abs": quantity.uncertainty_abs,
    }


def _value_payload(
    item: ComponentParameter | ComponentRating,
) -> dict[str, object]:
    return {
        "name": item.name,
        "quantity": _quantity_payload(item.quantity),
        "status": item.status.value,
        "reason": item.reason,
        "metadata": item.metadata,
    }
