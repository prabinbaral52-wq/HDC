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
