from dataclasses import FrozenInstanceError

import pytest

from engine.core.schemas import EpistemicStatus, Quantity
from engine.models import (
    ComponentParameter,
    ComponentRating,
    OperatingLimit,
    ResistorModel,
)


def test_component_models_are_immutable() -> None:
    resistor = ResistorModel(ref_des="R1")

    with pytest.raises(FrozenInstanceError):
        resistor.ref_des = "R2"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        resistor.resistance.status = EpistemicStatus.PROVEN  # type: ignore[misc]


def test_model_hash_is_independent_of_entry_order() -> None:
    parameters = (
        ComponentParameter(
            "resistance",
            Quantity(1000, "ohm", tolerance_pct=1, uncertainty_abs=0.1),
            EpistemicStatus.PROVEN,
        ),
        ComponentParameter(
            "power",
            Quantity(0.25, "W"),
            EpistemicStatus.PROVEN,
        ),
    )
    ratings = (
        ComponentRating(
            "voltage",
            Quantity(50, "V"),
            EpistemicStatus.PROVEN,
        ),
        ComponentRating(
            "power",
            Quantity(0.25, "W"),
            EpistemicStatus.PROVEN,
        ),
    )

    first = ResistorModel(
        ref_des="R1",
        parameters=parameters,
        ratings=ratings,
        datasheet_status=EpistemicStatus.PROVEN,
    )
    reordered = ResistorModel(
        ref_des="R1",
        parameters=tuple(reversed(parameters)),
        ratings=tuple(reversed(ratings)),
        datasheet_status=EpistemicStatus.PROVEN,
    )

    assert first.parameters == reordered.parameters
    assert first.model_sha256 == reordered.model_sha256
    assert first.resistance.quantity == Quantity(
        1000, "ohm", tolerance_pct=1, uncertainty_abs=0.1
    )


def test_omitted_parameters_ratings_limits_and_effects_are_not_modeled() -> None:
    resistor = ResistorModel(ref_des="R1")
    rating = ComponentRating("power")
    limit = OperatingLimit("temperature")

    assert resistor.resistance.status is EpistemicStatus.NOT_MODELED
    assert resistor.resistance.quantity is None
    assert "not provided" in resistor.resistance.reason
    assert resistor.datasheet_status is EpistemicStatus.NOT_MODELED
    assert "not provided" in resistor.datasheet_reason
    assert rating.status is EpistemicStatus.NOT_MODELED
    assert rating.quantity is None
    assert limit.status is EpistemicStatus.NOT_MODELED
    assert limit.minimum is None
    assert limit.maximum is None
    assert resistor.unmodeled_effects[0].status is EpistemicStatus.NOT_MODELED
    assert resistor.unmodeled_effects[0].reason


def test_unmodeled_values_cannot_be_given_a_modeled_status() -> None:
    with pytest.raises(ValueError, match="missing quantity"):
        ComponentParameter(
            "resistance",
            status=EpistemicStatus.PROVEN,
        )

    with pytest.raises(ValueError, match="cannot have NOT_MODELED"):
        ComponentRating(
            "power",
            quantity=Quantity(0.25, "W"),
        )
