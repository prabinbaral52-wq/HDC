import json
from pathlib import Path

from engine.core.schemas import EpistemicStatus, Quantity
from engine.models.component import ComponentParameter, ComponentRating, ResistorModel
from engine.solvers import solve_ohm_current, solve_resistor_power


def main() -> None:
    record = json.loads(Path("data/lab_ohm_loop.json").read_text())

    v_s = float(record["source_voltage_v"])
    r_ohm = float(record["resistor_ohm"])
    r_tol = float(record["resistor_tolerance_pct"])
    r_unc = float(record.get("resistor_uncertainty_ohm", 0.0))
    p_rating_w = float(record["power_rating_w"])

    i_meas = float(record["measured_current_a"])
    i_tol = float(record.get("current_tolerance_pct", 0.0))
    i_unc = float(record.get("current_uncertainty_a", 0.0))

    resistor = ResistorModel(
        ref_des=str(record["ref_des"]),
        parameters=(
            ComponentParameter(
                name="resistance",
                quantity=Quantity(
                    nominal=r_ohm,
                    unit="ohm",
                    tolerance_pct=r_tol,
                    uncertainty_abs=r_unc,
                ),
                status=EpistemicStatus.COMPUTED,
                reason="Lab circuit resistor specification.",
            ),
        ),
        ratings=(
            ComponentRating(
                name="power",
                quantity=Quantity(
                    nominal=p_rating_w,
                    unit="W",
                    tolerance_pct=0.0,
                    uncertainty_abs=0.0,
                ),
                status=EpistemicStatus.COMPUTED,
                reason="Nominal resistor power rating.",
            ),
        ),
        datasheet_status=EpistemicStatus.COMPUTED,
        datasheet_reason="Nominal power rating provided for lab comparison.",
    )

    voltage_q = Quantity(
        nominal=v_s,
        unit="V",
        tolerance_pct=0.0,
        uncertainty_abs=0.0,
    )
    ohm_res = solve_ohm_current(resistor, voltage_q)

    print("=== 1. HDC OHM'S LAW (solve_ohm_current: I = V / R) ===")
    print(f"HDC current status         : {ohm_res.status.value}")
    if ohm_res.quantity is not None:
        print(
            f"HDC modeled I             : {ohm_res.quantity.nominal:.6f} {ohm_res.quantity.unit} "
            f"(tol_pct={ohm_res.quantity.tolerance_pct:.3f}%, unc_abs={ohm_res.quantity.uncertainty_abs:.6f})"
        )
    print(f"Lab measured I             : {i_meas:.6f} A  (band [{i_meas - i_unc:.6f}, {i_meas + i_unc:.6f}])")
    if ohm_res.quantity is not None:
        print(f"Diff (modeled - measured)  : {ohm_res.quantity.nominal - i_meas:+.6f} A")

    current_q = Quantity(
        nominal=i_meas,
        unit="A",
        tolerance_pct=i_tol,
        uncertainty_abs=i_unc,
    )
    power_res = solve_resistor_power(
        resistor,
        current_q,
        current_status=EpistemicStatus.COMPUTED,
    )

    print("\n=== 2. HDC RESISTOR POWER (solve_resistor_power: P = I^2 * R) ===")
    print(f"P = V_s * I_meas           : {v_s * i_meas:.6f} W")
    print(f"P = V_s^2 / R_nom          : {(v_s ** 2) / r_ohm:.6f} W")
    print(f"HDC power status           : {power_res.status.value}")
    if power_res.quantity is not None:
        print(f"HDC P = I_meas^2 * R_nom   : {power_res.quantity.nominal:.6f} {power_res.quantity.unit}")
        print(f"HDC derived tol_pct        : {power_res.quantity.tolerance_pct}")
        print(f"HDC derived unc_abs        : {power_res.quantity.uncertainty_abs}")
    print(f"HDC power sha256           : {power_res.result_sha256}")


if __name__ == "__main__":
    main()
