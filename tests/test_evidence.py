from dataclasses import FrozenInstanceError

import pytest

from engine.analysis import AnalysisResult
from engine.core.schemas import AuditVerdict, EpistemicStatus, Quantity, canonical_sha256
from engine.evidence import (
    EvidenceBundle,
    EvidenceProvenance,
    EvidenceRecord,
    build_evidence_bundle,
    bundle_evidence,
    evidence_from_analysis,
    evidence_from_model,
    evidence_from_solver_result,
    evidence_from_validation,
    evidence_from_verdict,
)
from engine.models import (
    ComponentModel,
    ComponentParameter,
    ComponentRating,
    OperatingLimit,
    ResistorModel,
)
from engine.solvers import SolverResult, solve_resistor_power
from engine.validation import ValidationResult, validate_verdicts
from engine.verification import verify_operating_limit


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


def _record_with_parents(check_id: str, *parent_ids: str) -> EvidenceRecord:
    record = evidence_from_verdict(_verdict(check_id))
    # Graph fixtures need arbitrary IDs (including cycles), independent of the
    # record's content-derived ID.
    _set_parent_ids(record, *parent_ids)
    return record


def _set_parent_ids(record: EvidenceRecord, *parent_ids: str) -> None:
    object.__setattr__(
        record,
        "provenance",
        (
            EvidenceProvenance(
                "test",
                record.evidence_id,
                record.evidence_id,
                tuple(parent_ids),
            ),
        ),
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
    assert forward.dangling_parent_ids == ()


def test_evidence_bundle_reports_sorted_dangling_parent_ids() -> None:
    record = _record_with_parents("dangling", "missing-z", "missing-a", "missing-z")

    assert EvidenceBundle((record,)).dangling_parent_ids == ("missing-a", "missing-z")


def test_evidence_bundle_traverses_multi_hop_ancestors_and_dependents() -> None:
    root = _record_with_parents("root")
    middle = _record_with_parents("middle", root.evidence_id)
    leaf = _record_with_parents("leaf", middle.evidence_id)
    bundle = EvidenceBundle((leaf, root, middle))

    assert bundle.ancestor_records(leaf.evidence_id) == tuple(
        sorted((root, middle), key=lambda record: record.evidence_id)
    )
    assert bundle.dependent_records(root.evidence_id) == tuple(
        sorted((middle, leaf), key=lambda record: record.evidence_id)
    )


def test_evidence_bundle_traversal_is_cycle_safe() -> None:
    first = _record_with_parents("cycle-first")
    second = _record_with_parents("cycle-second")
    _set_parent_ids(first, second.evidence_id)
    _set_parent_ids(second, first.evidence_id)
    bundle = EvidenceBundle((first, second))

    assert bundle.ancestor_records(first.evidence_id) == (second,)
    assert bundle.dependent_records(first.evidence_id) == (second,)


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


def test_evidence_helpers_default_to_unlinked_provenance() -> None:
    model = ComponentModel(ref_des="U2")
    verdict = _verdict()
    solver = _solver()
    analysis = AnalysisResult(
        target="design",
        status=EpistemicStatus.COMPUTED,
        summary="Analysis completed.",
        reasons=(),
        provenance=(),
    )
    validation = ValidationResult(
        target="design",
        status=EpistemicStatus.COMPUTED,
        summary="Validation completed.",
        reasons=(),
        provenance=(),
    )
    records = (
        evidence_from_model(model),
        evidence_from_verdict(verdict),
        evidence_from_solver_result(solver),
        evidence_from_analysis(analysis),
        evidence_from_validation(validation),
    )
    assert all(record.provenance[0].parent_ids == () for record in records)

    assert build_evidence_bundle(
        models=(model,),
        verdicts=(verdict,),
        solver_results=(solver,),
        analyses=(analysis,),
        validations=(validation,),
    ) == bundle_evidence(records)


def test_explicit_parent_ids_are_normalized_and_rehash_evidence() -> None:
    model = ComponentModel(ref_des="U2")
    verdict = _verdict()
    solver = _solver()
    analysis = AnalysisResult(
        target="design",
        status=EpistemicStatus.COMPUTED,
        summary="Analysis completed.",
        reasons=(),
        provenance=(),
    )
    validation = ValidationResult(
        target="design",
        status=EpistemicStatus.COMPUTED,
        summary="Validation completed.",
        reasons=(),
        provenance=(),
    )
    conversions = (
        (evidence_from_model, model),
        (evidence_from_verdict, verdict),
        (evidence_from_solver_result, solver),
        (evidence_from_analysis, analysis),
        (evidence_from_validation, validation),
    )
    unlinked = tuple(converter(source) for converter, source in conversions)
    linked = tuple(
        converter(source, parent_ids=("z-parent", "a-parent", "z-parent"))
        for converter, source in conversions
    )

    for original, record in zip(unlinked, linked):
        assert record.provenance[0].parent_ids == ("a-parent", "z-parent")
        assert record.provenance[0].provenance_id != original.provenance[0].provenance_id
        assert record.evidence_id != original.evidence_id
    assert bundle_evidence(linked).bundle_id != bundle_evidence(unlinked).bundle_id


def test_parent_map_resolves_multihop_links_to_converged_evidence_ids() -> None:
    model = ComponentModel(ref_des="U2")
    solver = _solver()
    validation = ValidationResult(
        target="design",
        status=EpistemicStatus.COMPUTED,
        summary="Validation completed.",
        reasons=(),
        provenance=(),
    )
    unlinked_model = evidence_from_model(model)
    unlinked_solver = evidence_from_solver_result(solver)
    unlinked_validation = evidence_from_validation(validation)
    parent_map = {
        solver.result_sha256: (model.model_sha256,),
        validation.validation_id: (solver.result_sha256,),
    }

    linked = build_evidence_bundle(
        models=(model,),
        solver_results=(solver,),
        validations=(validation,),
        parent_map=parent_map,
    )
    by_kind = {record.kind: record for record in linked.records}
    linked_model = by_kind["component_model"]
    linked_solver = by_kind["solver_result"]
    linked_validation = by_kind["validation_result"]

    assert linked_solver.provenance[0].parent_ids == (linked_model.evidence_id,)
    assert linked_validation.provenance[0].parent_ids == (linked_solver.evidence_id,)
    assert linked_solver.evidence_id != unlinked_solver.evidence_id
    assert linked_validation.evidence_id != unlinked_validation.evidence_id
    assert linked_model.evidence_id == unlinked_model.evidence_id

    changed = build_evidence_bundle(
        models=(model,),
        solver_results=(solver,),
        validations=(validation,),
        parent_map={
            solver.result_sha256: (model.model_sha256,),
            validation.validation_id: (model.model_sha256,),
        },
    )
    assert changed.bundle_id != linked.bundle_id


def test_end_to_end_pipeline_evidence_bundle_is_deterministic_and_linked() -> None:
    def run_pipeline(resistance: float) -> EvidenceBundle:
        resistor = ResistorModel(
            ref_des="R1",
            parameters=(
                ComponentParameter(
                    "resistance",
                    Quantity(
                        resistance,
                        "ohm",
                        tolerance_pct=1.0,
                        uncertainty_abs=1.0,
                    ),
                    EpistemicStatus.COMPUTED,
                ),
            ),
            ratings=(
                ComponentRating(
                    "power",
                    Quantity(2.0, "W", tolerance_pct=5.0, uncertainty_abs=0.1),
                    EpistemicStatus.COMPUTED,
                ),
            ),
            operating_limits=(
                OperatingLimit(
                    "resistance",
                    maximum=Quantity(
                        1200.0, "ohm", tolerance_pct=0.0, uncertainty_abs=0.0
                    ),
                    status=EpistemicStatus.COMPUTED,
                ),
            ),
            datasheet_status=EpistemicStatus.COMPUTED,
        )
        solver_result = solve_resistor_power(
            resistor,
            Quantity(0.02, "A", tolerance_pct=1.0, uncertainty_abs=0.001),
        )
        verdict = verify_operating_limit(resistor, "resistance", "resistance")
        validation = validate_verdicts((verdict,), target="R1")
        assert solver_result.status is EpistemicStatus.COMPUTED
        assert verdict.status is EpistemicStatus.COMPUTED
        assert validation.status is EpistemicStatus.COMPUTED
        parent_map = {
            solver_result.result_sha256: (resistor.model_sha256,),
            verdict.check_id: (resistor.model_sha256,),
            validation.validation_id: (verdict.check_id,),
        }

        return build_evidence_bundle(
            models=(resistor,),
            solver_results=(solver_result,),
            verdicts=(verdict,),
            validations=(validation,),
            parent_map=parent_map,
        )

    bundle = run_pipeline(1000.0)
    repeated = run_pipeline(1000.0)
    assert bundle == repeated
    assert bundle.bundle_id == repeated.bundle_id
    assert bundle.dangling_parent_ids == ()

    by_kind = {record.kind: record for record in bundle.records}
    model = by_kind["component_model"]
    solver = by_kind["solver_result"]
    verdict = by_kind["verification_verdict"]
    validation = by_kind["validation_result"]
    assert solver.provenance[0].parent_ids == (model.evidence_id,)
    assert verdict.provenance[0].parent_ids == (model.evidence_id,)
    assert validation.provenance[0].parent_ids == (verdict.evidence_id,)
    assert bundle.ancestor_records(validation.evidence_id) == tuple(
        sorted((model, verdict), key=lambda record: record.evidence_id)
    )
    assert bundle.dependent_records(model.evidence_id) == tuple(
        sorted((solver, verdict, validation), key=lambda record: record.evidence_id)
    )

    changed = run_pipeline(1050.0)
    changed_by_kind = {record.kind: record for record in changed.records}
    assert changed_by_kind["component_model"].evidence_id != model.evidence_id
    assert changed_by_kind["solver_result"].evidence_id != solver.evidence_id
    assert changed_by_kind["verification_verdict"].evidence_id != verdict.evidence_id
    assert changed_by_kind["validation_result"].evidence_id != validation.evidence_id
    assert changed.bundle_id != bundle.bundle_id


def test_parent_map_cycles_terminate_deterministically() -> None:
    model = ComponentModel(ref_des="U2")
    solver = _solver()
    parent_map = {
        model.model_sha256: (solver.result_sha256,),
        solver.result_sha256: (model.model_sha256,),
    }

    first = build_evidence_bundle(
        models=(model,),
        solver_results=(solver,),
        parent_map=parent_map,
    )
    second = build_evidence_bundle(
        models=(model,),
        solver_results=(solver,),
        parent_map=parent_map,
    )

    assert first == second
    assert len(first.records) == 2
    assert all(record.provenance[0].parent_ids for record in first.records)
