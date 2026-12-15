from engine.core.schemas import CircuitSpec, ComponentSpec


def test_component_and_circuit_order_do_not_change_digest() -> None:
    resistor = ComponentSpec.create(
        "R1",
        "resistor",
        ("2", "1"),
        parameters={"tolerance": 0.05, "resistance": 1000},
        ratings={"power": 0.25, "voltage": 50},
    )
    capacitor = ComponentSpec.create(
        "C1",
        "capacitor",
        ("B", "A"),
        parameters={"capacitance": 1e-6},
        ratings={"voltage": 16},
    )

    resistor_reordered = ComponentSpec.create(
        "R1",
        "resistor",
        ("1", "2"),
        parameters={"resistance": 1000, "tolerance": 0.05},
        ratings={"voltage": 50, "power": 0.25},
    )
    capacitor_reordered = ComponentSpec.create(
        "C1",
        "capacitor",
        ("A", "B"),
        parameters={"capacitance": 1e-6},
        ratings={"voltage": 16},
    )

    circuit = CircuitSpec("example", (resistor, capacitor))
    reordered_circuit = CircuitSpec(
        "example", (capacitor_reordered, resistor_reordered)
    )

    assert circuit == reordered_circuit
    assert circuit.input_sha256 == reordered_circuit.input_sha256



def test_end_to_end_pipeline_ids_are_deterministic_and_order_independent() -> None:
    from engine.analysis import analyze_design
    from engine.core.schemas import AuditVerdict, EpistemicStatus, Quantity
    from engine.evidence import build_evidence_bundle
    from engine.models import ComponentParameter, ResistorModel
    from engine.solvers import solve_resistor_power
    from engine.validation import validate_design

    r1 = ResistorModel(ref_des="R1", parameters=(ComponentParameter("resistance", Quantity(1000.0, "ohm", tolerance_pct=5.0, uncertainty_abs=1.0), EpistemicStatus.COMPUTED),), datasheet_status=EpistemicStatus.COMPUTED, unmodeled_effects=())
    r2 = ResistorModel(ref_des="R2", parameters=(ComponentParameter("resistance", Quantity(500.0, "ohm", tolerance_pct=1.0, uncertainty_abs=0.5), EpistemicStatus.COMPUTED),), datasheet_status=EpistemicStatus.COMPUTED, unmodeled_effects=())
    current = Quantity(0.01, "A", tolerance_pct=1.0, uncertainty_abs=0.0001)
    p1 = solve_resistor_power(r1, current, EpistemicStatus.COMPUTED)
    p2 = solve_resistor_power(r2, current, EpistemicStatus.COMPUTED)
    v1 = AuditVerdict("chk-1", "R1", EpistemicStatus.COMPUTED, "R1 ok", {"inputs": ("R1",)})
    v2 = AuditVerdict("chk-2", "R2", EpistemicStatus.COMPUTED, "R2 ok", {"inputs": ("R2",)})
    ana_a = analyze_design((r1, r2), (v1, v2), (p1, p2))
    ana_b = analyze_design((r2, r1), (v2, v1), (p2, p1))
    val_a = validate_design((r1, r2), (v1, v2), (p1, p2), ana_a)
    val_b = validate_design((r2, r1), (v2, v1), (p2, p1), ana_b)
    bun_a = build_evidence_bundle(models=(r1, r2), verdicts=(v1, v2), solver_results=(p1, p2), analyses=(ana_a,), validations=(val_a,))
    bun_b = build_evidence_bundle(models=(r2, r1), verdicts=(v2, v1), solver_results=(p2, p1), analyses=(ana_b,), validations=(val_b,))
    assert val_a.validation_id == val_b.validation_id
    assert ana_a.analysis_id == ana_b.analysis_id
    assert bun_a.bundle_id == bun_b.bundle_id
