from dataclasses import FrozenInstanceError

import pytest

from engine.analysis import AnalysisResult
from engine.core.schemas import AuditVerdict, EpistemicStatus, Quantity, canonical_sha256
from engine.evidence import (
    EvidenceBundle,
    EvidenceProvenance,
    build_evidence_bundle,
    evidence_from_model,
    evidence_from_solver_result,
    evidence_from_verdict,
)
from engine.models import (
    ComponentModel,
    ComponentRating,
)
from engine.solvers import SolverResult
from engine.validation import ValidationResult


def _verdict(check_id: str = "check-1") -> AuditVerdict:
    return AuditVerdict(
        check_id=check_id,
        target="R1",
        status=EpistemicStatus.COMPUTED,
        summary="Check completed.",
        provenance={"rule": "limit", "inputs": ("R1",)},
    )


def _solver() -> SolverResult:
    return SolverResult(
        solver="power",
        target="R1",
        status=EpistemicStatus.COMPUTED,
        quantity=Quantity(2.0, "W", tolerance_pct=5.0, uncertainty_abs=0.2),
        summary="Power calculated.",
        provenance=(("input", "source"),),
        limitations=("thermal drift is not modeled",),
    )


def test_evidence_records_and_bundle_are_deterministic_and_order_independent() -> None:
    first = _verdict()
    same = _verdict()
    assert evidence_from_verdict(first) == evidence_from_verdict(same)
    assert evidence_from_verdict(first).evidence_id == evidence_from_verdict(same).evidence_id

    records = (
        evidence_from_verdict(first),
        evidence_from_solver_result(_solver()),
    )
    forward = build_evidence_bundle(
        verdicts=(first,),
        solver_results=(_solver(),),
    )
    backward = build_evidence_bundle(
        solver_results=(_solver(),),
        verdicts=(first,),
    )
    assert forward == backward
    assert forward.bundle_id == backward.bundle_id
    assert forward.records == tuple(sorted(records, key=lambda item: item.evidence_id))


def test_not_modeled_reasons_ratings_and_limitations_are_preserved() -> None:
    model = ComponentModel(
        ref_des="U1",
        ratings=(
            ComponentRating(
                name="voltage",
                status=EpistemicStatus.NOT_MODELED,
                reason="No datasheet rating supplied.",
            ),
        ),
    )
    record = evidence_from_model(model)
    assert record.status is EpistemicStatus.NOT_MODELED
    assert any("No datasheet rating supplied." in reason for reason in record.reasons)
    assert record.details["ratings"][0]["status"] == "NOT_MODELED"
    assert record.details["unmodeled_effects"][0]["status"] == "NOT_MODELED"

    solver_record = evidence_from_solver_result(
        SolverResult(
            solver="power",
            target="R1",
            status=EpistemicStatus.NOT_MODELED,
            quantity=None,
            summary="Power rating is NOT_MODELED: not supplied.",
            provenance=(),
            limitations=("thermal behavior is outside the model",),
        )
    )
    assert solver_record.status is EpistemicStatus.NOT_MODELED
    assert solver_record.reasons == (
        "Power rating is NOT_MODELED: not supplied.",
    )
    assert solver_record.limitations == ("thermal behavior is outside the model",)


def test_evidence_records_snapshot_mutable_source_provenance() -> None:
    provenance = {"inputs": ["R1"]}
    verdict = AuditVerdict(
        check_id="check",
        target="R1",
        status=EpistemicStatus.NOT_MODELED,
        summary="Required boundary is unavailable.",
        provenance=provenance,
    )
    record = evidence_from_verdict(verdict)
    provenance["inputs"].append("R2")

    assert record.details["provenance"]["inputs"] == ["R1"]
    assert record.status is EpistemicStatus.NOT_MODELED
    assert record.reasons == ("Required boundary is unavailable.",)


def test_evidence_types_are_immutable_and_details_are_detached() -> None:
    record = evidence_from_solver_result(_solver())
    with pytest.raises(FrozenInstanceError):
        record.status = EpistemicStatus.NOT_MODELED  # type: ignore[misc]
    changed_details = record.details
    changed_details["limitations"].append("changed")
    assert record.details["limitations"] == ["thermal drift is not modeled"]

    bundle = EvidenceBundle((record,))
    with pytest.raises(FrozenInstanceError):
        bundle.bundle_id = "changed"  # type: ignore[misc]


def test_hashes_are_canonical_and_quantity_uncertainties_stay_separate() -> None:
    quantity = Quantity(2.0, "W", tolerance_pct=5.0, uncertainty_abs=0.2)
    record = evidence_from_solver_result(_solver())
    assert record.quantity == quantity
    assert record.details["quantity"] == {
        "nominal": 2.0,
        "tolerance_pct": 5.0,
        "uncertainty_abs": 0.2,
        "unit": "W",
    }

    provenance = EvidenceProvenance("model", "R1", "abc", ("z", "a", "a"))
    assert provenance.parent_ids == ("a", "z")
    assert provenance.provenance_id == canonical_sha256(
        {
            "parent_ids": ("a", "z"),
            "source_id": "R1",
            "source_sha256": "abc",
            "source_type": "model",
        }
    )


def test_analysis_and_validation_are_packaged_without_status_rewriting() -> None:
    analysis = AnalysisResult(
        target="design",
        status=EpistemicStatus.NOT_MODELED,
        summary="Analysis is incomplete.",
        reasons=("missing rating",),
        provenance=(("models", ("model-id",)),),
    )
    validation = ValidationResult(
        target="design",
        status=EpistemicStatus.NOT_MODELED,
        summary="Validation is incomplete.",
        reasons=("missing boundary",),
        provenance=(("component_models", ("model-id",)),),
    )
    bundle = build_evidence_bundle(analyses=(analysis,), validations=(validation,))

    assert [record.status for record in bundle.records] == [
        EpistemicStatus.NOT_MODELED,
        EpistemicStatus.NOT_MODELED,
    ]
    assert {reason for record in bundle.records for reason in record.reasons} == {
        "missing boundary",
        "missing rating",
    }
