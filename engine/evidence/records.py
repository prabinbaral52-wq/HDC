from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

from engine.analysis import AnalysisResult
from engine.core.schemas import (
    AuditVerdict,
    EpistemicStatus,
    Quantity,
    canonical_sha256,
)
from engine.models import ComponentModel
from engine.solvers import SolverResult
from engine.validation import ValidationResult


@dataclass(frozen=True)
class EvidenceProvenance:
    """Immutable pointer to the source artifact behind a piece of evidence."""

    source_type: str
    source_id: str
    source_sha256: str
    parent_ids: tuple[str, ...] = ()
    provenance_id: str = field(init=False)

    def __post_init__(self) -> None:
        parents = tuple(sorted(set(self.parent_ids)))
        object.__setattr__(self, "parent_ids", parents)
        object.__setattr__(
            self,
            "provenance_id",
            canonical_sha256(
                {
                    "parent_ids": parents,
                    "source_id": self.source_id,
                    "source_sha256": self.source_sha256,
                    "source_type": self.source_type,
                }
            ),
        )


@dataclass(frozen=True)
class EvidenceRecord:
    """Deterministic, immutable packaging of one engine artifact."""

    kind: str
    target: str
    status: EpistemicStatus
    summary: str
    quantity: Quantity | None = None
    reasons: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    provenance: tuple[EvidenceProvenance, ...] = ()
    details_json: str = "{}"
    evidence_id: str = field(init=False)

    def __post_init__(self) -> None:
        reasons = tuple(sorted(set(self.reasons)))
        limitations = tuple(sorted(set(self.limitations)))
        provenance = tuple(
            sorted(self.provenance, key=lambda item: item.provenance_id)
        )
        details_json = _canonical_json(json.loads(self.details_json))
        object.__setattr__(self, "reasons", reasons)
        object.__setattr__(self, "limitations", limitations)
        object.__setattr__(self, "provenance", provenance)
        object.__setattr__(self, "details_json", details_json)
        object.__setattr__(
            self,
            "evidence_id",
            f"evidence:{canonical_sha256(self._canonical_payload())}",
        )

    @property
    def details(self) -> Any:
        """Return a detached view of the canonical source details."""
        return json.loads(self.details_json)

    def _canonical_payload(self) -> dict[str, object]:
        return {
            "details_json": self.details_json,
            "kind": self.kind,
            "limitations": self.limitations,
            "provenance": tuple(
                item.provenance_id for item in self.provenance
            ),
            "quantity": _quantity_payload(self.quantity),
            "reasons": self.reasons,
            "status": self.status.value,
            "summary": self.summary,
            "target": self.target,
        }


@dataclass(frozen=True)
class EvidenceBundle:
    """Order-independent collection of immutable evidence records."""

    records: tuple[EvidenceRecord, ...]
    bundle_id: str = field(init=False)

    def __post_init__(self) -> None:
        records = tuple(sorted(self.records, key=lambda item: item.evidence_id))
        object.__setattr__(self, "records", records)
        object.__setattr__(
            self,
            "bundle_id",
            f"bundle:{canonical_sha256(tuple(record.evidence_id for record in records))}",
        )

    @property
    def dangling_parent_ids(self) -> tuple[str, ...]:
        """Return sorted parent IDs that do not identify a record in this bundle."""
        record_ids = {record.evidence_id for record in self.records}
        return tuple(
            sorted(
                {
                    parent_id
                    for record in self.records
                    for provenance in record.provenance
                    for parent_id in provenance.parent_ids
                    if parent_id not in record_ids
                }
            )
        )

    def ancestor_records(self, evidence_id: str) -> tuple[EvidenceRecord, ...]:
        """Return all reachable upstream records, sorted by evidence ID."""
        records_by_id = {record.evidence_id: record for record in self.records}
        visited = {evidence_id}
        pending = [evidence_id]
        ancestors: dict[str, EvidenceRecord] = {}
        while pending:
            current_id = pending.pop()
            record = records_by_id.get(current_id)
            if record is None:
                continue
            for provenance in record.provenance:
                for parent_id in provenance.parent_ids:
                    if parent_id not in visited:
                        visited.add(parent_id)
                        parent = records_by_id.get(parent_id)
                        if parent is not None:
                            ancestors[parent_id] = parent
                            pending.append(parent_id)
        return tuple(ancestors[key] for key in sorted(ancestors))

    def dependent_records(self, evidence_id: str) -> tuple[EvidenceRecord, ...]:
        """Return all reachable downstream records, sorted by evidence ID."""
        dependents_by_parent: dict[str, list[EvidenceRecord]] = {}
        for record in self.records:
            for provenance in record.provenance:
                for parent_id in provenance.parent_ids:
                    dependents_by_parent.setdefault(parent_id, []).append(record)

        visited = {evidence_id}
        pending = [evidence_id]
        dependents: dict[str, EvidenceRecord] = {}
        while pending:
            current_id = pending.pop()
            for record in dependents_by_parent.get(current_id, []):
                record_id = record.evidence_id
                if record_id not in visited:
                    visited.add(record_id)
                    dependents[record_id] = record
                    pending.append(record_id)
        return tuple(dependents[key] for key in sorted(dependents))


def evidence_from_model(
    model: ComponentModel,
    *,
    parent_ids: tuple[str, ...] = (),
) -> EvidenceRecord:
    """Package a component model, including its unmodeled entries and boundaries."""
    details = {
        "component_kind": model.component_kind,
        "datasheet_reason": model.datasheet_reason,
        "datasheet_status": model.datasheet_status.value,
        "model_sha256": model.model_sha256,
        "parameters": [
            _component_value_payload(item) for item in model.parameters
        ],
        "ratings": [_component_value_payload(item) for item in model.ratings],
        "operating_limits": [
            {
                "maximum": _quantity_payload(item.maximum),
                "metadata": item.metadata,
                "minimum": _quantity_payload(item.minimum),
                "name": item.name,
                "reason": item.reason,
                "status": item.status.value,
            }
            for item in model.operating_limits
        ],
        "unmodeled_effects": [
            {
                "metadata": item.metadata,
                "name": item.name,
                "reason": item.reason,
                "status": item.status.value,
            }
            for item in model.unmodeled_effects
        ],
    }
    statuses = (
        model.datasheet_status,
        *(item.status for item in model.parameters),
        *(item.status for item in model.ratings),
        *(item.status for item in model.operating_limits),
        *(item.status for item in model.unmodeled_effects),
    )
    status = _aggregate_status(statuses)
    reasons: list[str] = []
    if model.datasheet_status is EpistemicStatus.NOT_MODELED:
        reasons.append(f"Datasheet ratings: {model.datasheet_reason}")
    reasons.extend(
        f"Parameter {item.name!r}: {item.reason}"
        for item in model.parameters
        if item.status is EpistemicStatus.NOT_MODELED
    )
    reasons.extend(
        f"Rating {item.name!r}: {item.reason}"
        for item in model.ratings
        if item.status is EpistemicStatus.NOT_MODELED
    )
    reasons.extend(
        f"Operating limit {item.name!r}: {item.reason}"
        for item in model.operating_limits
        if item.status is EpistemicStatus.NOT_MODELED
    )
    reasons.extend(
        f"Physical effect {item.name!r}: {item.reason}"
        for item in model.unmodeled_effects
    )
    return _record(
        kind="component_model",
        target=model.ref_des,
        status=status,
        summary=f"Component model {model.ref_des} packaged.",
        reasons=tuple(reasons),
        provenance=_source_provenance(
            "component_model", model.model_sha256, model.model_sha256, parent_ids
        ),
        details=details,
    )


def evidence_from_verdict(
    verdict: AuditVerdict,
    *,
    parent_ids: tuple[str, ...] = (),
) -> EvidenceRecord:
    """Package a verification verdict without rewriting its outcome."""
    details = {
        "check_id": verdict.check_id,
        "provenance": verdict.provenance,
        "status": verdict.status.value,
        "summary": verdict.summary,
        "target": verdict.target,
    }
    source_sha256 = canonical_sha256(details)
    reasons = (verdict.summary,) if verdict.status is EpistemicStatus.NOT_MODELED else ()
    return _record(
        kind="verification_verdict",
        target=verdict.target,
        status=verdict.status,
        summary=verdict.summary,
        reasons=reasons,
        provenance=_source_provenance(
            "verification_verdict", verdict.check_id, source_sha256, parent_ids
        ),
        details=details,
    )


def evidence_from_solver_result(
    result: SolverResult,
    *,
    parent_ids: tuple[str, ...] = (),
) -> EvidenceRecord:
    """Package solver output, preserving its quantity and stated limitations."""
    details = {
        "limitations": result.limitations,
        "provenance": result.provenance,
        "quantity": _quantity_payload(result.quantity),
        "result_sha256": result.result_sha256,
        "solver": result.solver,
    }
    reasons = (result.summary,) if result.status is EpistemicStatus.NOT_MODELED else ()
    return _record(
        kind="solver_result",
        target=result.target,
        status=result.status,
        summary=result.summary,
        quantity=result.quantity,
        reasons=reasons,
        limitations=result.limitations,
        provenance=_source_provenance(
            "solver_result", result.result_sha256, result.result_sha256, parent_ids
        ),
        details=details,
    )


def evidence_from_analysis(
    analysis: AnalysisResult,
    *,
    parent_ids: tuple[str, ...] = (),
) -> EvidenceRecord:
    """Package analysis status, reasons, and provenance as supplied."""
    details = {
        "analysis_id": analysis.analysis_id,
        "provenance": analysis.provenance,
        "reasons": analysis.reasons,
    }
    return _record(
        kind="analysis_result",
        target=analysis.target,
        status=analysis.status,
        summary=analysis.summary,
        reasons=analysis.reasons,
        provenance=_source_provenance(
            "analysis_result", analysis.analysis_id, analysis.analysis_id, parent_ids
        ),
        details=details,
    )


def evidence_from_validation(
    validation: ValidationResult,
    *,
    parent_ids: tuple[str, ...] = (),
) -> EvidenceRecord:
    """Package validation status, reasons, and provenance as supplied."""
    details = {
        "provenance": validation.provenance,
        "reasons": validation.reasons,
        "validation_id": validation.validation_id,
    }
    return _record(
        kind="validation_result",
        target=validation.target,
        status=validation.status,
        summary=validation.summary,
        reasons=validation.reasons,
        provenance=_source_provenance(
            "validation_result",
            validation.validation_id,
            validation.validation_id,
            parent_ids,
        ),
        details=details,
    )


def bundle_evidence(records: tuple[EvidenceRecord, ...] | list[EvidenceRecord]) -> EvidenceBundle:
    """Create an order-independent bundle from already packaged records."""
    return EvidenceBundle(tuple(records))


def build_evidence_bundle(
    *,
    models: tuple[ComponentModel, ...] | list[ComponentModel] = (),
    verdicts: tuple[AuditVerdict, ...] | list[AuditVerdict] = (),
    solver_results: tuple[SolverResult, ...] | list[SolverResult] = (),
    analyses: tuple[AnalysisResult, ...] | list[AnalysisResult] = (),
    validations: tuple[ValidationResult, ...] | list[ValidationResult] = (),
    parent_map: Mapping[str, tuple[str, ...]] | None = None,
) -> EvidenceBundle:
    """Package supplied artifacts and resolve optional source-ID parent links."""
    records = tuple(
        record
        for record in (
            *(evidence_from_model(model) for model in models),
            *(evidence_from_verdict(verdict) for verdict in verdicts),
            *(evidence_from_solver_result(result) for result in solver_results),
            *(evidence_from_analysis(analysis) for analysis in analyses),
            *(evidence_from_validation(validation) for validation in validations),
        )
    )
    if not parent_map:
        return EvidenceBundle(records)

    source_indices = {
        record.provenance[0].source_id: index
        for index, record in enumerate(records)
    }
    base_ids = tuple(record.evidence_id for record in records)
    resolving: set[int] = set()
    resolved: dict[int, EvidenceRecord] = {}

    def resolve(index: int) -> EvidenceRecord:
        if index in resolved:
            return resolved[index]

        record = records[index]
        source_id = record.provenance[0].source_id
        if index in resolving:
            return record

        resolving.add(index)
        parent_ids: list[str] = []
        for parent_source_id in parent_map.get(source_id, ()):
            parent_index = source_indices.get(parent_source_id)
            parent_ids.append(
                base_ids[parent_index]
                if parent_index is not None and parent_index in resolving
                else (
                    resolve(parent_index).evidence_id
                    if parent_index is not None
                    else parent_source_id
                )
            )
        resolving.remove(index)

        provenance = replace(record.provenance[0], parent_ids=tuple(parent_ids))
        resolved[index] = replace(record, provenance=(provenance,))
        return resolved[index]

    return EvidenceBundle(tuple(resolve(index) for index in range(len(records))))


def _record(
    *,
    kind: str,
    target: str,
    status: EpistemicStatus,
    summary: str,
    details: Any,
    provenance: tuple[EvidenceProvenance, ...],
    quantity: Quantity | None = None,
    reasons: tuple[str, ...] = (),
    limitations: tuple[str, ...] = (),
) -> EvidenceRecord:
    return EvidenceRecord(
        kind=kind,
        target=target,
        status=status,
        summary=summary,
        quantity=quantity,
        reasons=reasons,
        limitations=limitations,
        provenance=provenance,
        details_json=_canonical_json(details),
    )


def _source_provenance(
    source_type: str,
    source_id: str,
    source_sha256: str,
    parent_ids: tuple[str, ...] = (),
) -> tuple[EvidenceProvenance, ...]:
    return (
        EvidenceProvenance(
            source_type=source_type,
            source_id=source_id,
            source_sha256=source_sha256,
            parent_ids=parent_ids,
        ),
    )


def _aggregate_status(statuses: tuple[EpistemicStatus, ...]) -> EpistemicStatus:
    for status in (
        EpistemicStatus.VIOLATION,
        EpistemicStatus.NOT_MODELED,
        EpistemicStatus.COMPUTED,
        EpistemicStatus.PROVEN,
    ):
        if status in statuses:
            return status
    return EpistemicStatus.NOT_MODELED


def _component_value_payload(item: Any) -> dict[str, object]:
    return {
        "metadata": item.metadata,
        "name": item.name,
        "quantity": _quantity_payload(item.quantity),
        "reason": item.reason,
        "status": item.status.value,
    }


def _quantity_payload(quantity: Quantity | None) -> dict[str, object] | None:
    if quantity is None:
        return None
    return {
        "nominal": quantity.nominal,
        "tolerance_pct": quantity.tolerance_pct,
        "uncertainty_abs": quantity.uncertainty_abs,
        "unit": quantity.unit,
    }


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
