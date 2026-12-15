from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from engine.core.schemas.epistemic import canonical_sha256


@dataclass(frozen=True)
class ComponentSpec:
    ref_des: str
    kind: str
    pins: tuple[str, ...]
    parameters: tuple[tuple[str, Any], ...]
    ratings: tuple[tuple[str, Any], ...]

    @classmethod
    def create(
        cls,
        ref_des: str,
        kind: str,
        pins: Sequence[str],
        parameters: Mapping[str, Any] | None = None,
        ratings: Mapping[str, Any] | None = None,
    ) -> ComponentSpec:
        normalized_pins = tuple(sorted(pin.strip() for pin in pins))
        return cls(
            ref_des=ref_des.strip(),
            kind=kind.strip(),
            pins=normalized_pins,
            parameters=_normalize_entries(parameters),
            ratings=_normalize_entries(ratings),
        )


@dataclass(frozen=True)
class CircuitSpec:
    name: str
    components: tuple[ComponentSpec, ...]
    input_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        sorted_components = tuple(sorted(self.components, key=lambda item: item.ref_des))
        object.__setattr__(self, "components", sorted_components)
        payload = {
            "name": self.name,
            "components": [
                {
                    "ref_des": component.ref_des,
                    "kind": component.kind,
                    "pins": component.pins,
                    "parameters": component.parameters,
                    "ratings": component.ratings,
                }
                for component in sorted_components
            ],
        }
        object.__setattr__(self, "input_sha256", canonical_sha256(payload))


def _normalize_entries(
    entries: Mapping[str, Any] | None,
) -> tuple[tuple[str, Any], ...]:
    if entries is None:
        return ()

    normalized = [(key.strip(), value) for key, value in entries.items()]
    if len({key for key, _ in normalized}) != len(normalized):
        raise ValueError("Parameter and rating keys must be unique after normalization")
    return tuple(sorted(normalized, key=lambda entry: entry[0]))
