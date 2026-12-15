"""Public, deterministic entrypoints for HDC's frozen engine layers."""

from engine.analysis import AnalysisResult, analyze_assessments, analyze_design
from engine.core.schemas import (
    AuditVerdict,
    CircuitSpec,
    ComponentSpec,
    EpistemicStatus,
    Quantity,
    canonical_sha256,
)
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
    CapacitorModel,
    ComponentModel,
    ComponentParameter,
    ComponentRating,
    InductorModel,
    OperatingLimit,
    ResistorModel,
    UnmodeledEffect,
)
from engine.solvers import (
    SolverResult,
    solve_inductor_energy as _solve_inductor_energy,
    solve_rc_time_constant,
    solve_resistor_power as _solve_resistor_power,
)
from engine.validation import (
    ValidationResult,
    validate_analysis_result,
    validate_component_model,
    validate_design,
    validate_models,
    validate_quantity,
    validate_solver_results,
    validate_verdicts,
)
from engine.verification import (
    verify_component_operating_limits,
    verify_operating_limit,
)


def solve_resistor_power(
    resistor: ResistorModel,
    current: Quantity,
    *,
    current_status: EpistemicStatus,
) -> SolverResult:
    """Solve resistor power with an explicitly declared current status."""
    return _solve_resistor_power(resistor, current, current_status)


def solve_inductor_energy(
    inductor: InductorModel,
    current: Quantity,
    *,
    current_status: EpistemicStatus,
) -> SolverResult:
    """Solve inductor energy with an explicitly declared current status."""
    return _solve_inductor_energy(inductor, current, current_status)


__all__ = [
    "AnalysisResult",
    "AuditVerdict",
    "CapacitorModel",
    "CircuitSpec",
    "ComponentModel",
    "ComponentParameter",
    "ComponentRating",
    "ComponentSpec",
    "EpistemicStatus",
    "EvidenceBundle",
    "EvidenceProvenance",
    "EvidenceRecord",
    "InductorModel",
    "OperatingLimit",
    "Quantity",
    "ResistorModel",
    "SolverResult",
    "UnmodeledEffect",
    "ValidationResult",
    "analyze_assessments",
    "analyze_design",
    "build_evidence_bundle",
    "bundle_evidence",
    "canonical_sha256",
    "evidence_from_analysis",
    "evidence_from_model",
    "evidence_from_solver_result",
    "evidence_from_validation",
    "evidence_from_verdict",
    "solve_inductor_energy",
    "solve_rc_time_constant",
    "solve_resistor_power",
    "validate_analysis_result",
    "validate_component_model",
    "validate_design",
    "validate_models",
    "validate_quantity",
    "validate_solver_results",
    "validate_verdicts",
    "verify_component_operating_limits",
    "verify_operating_limit",
]
