"""
The parameters of the flyby fleet example, declared. Their values are in params.csv.

machina's params tool keeps the two in step and never guesses a value:

    cd examples
    python -m machina params check --csv flyby_fleet/params.csv --modules flyby_fleet.parameters
"""

from machina.params import param


def _declare(name, unit, lo, hi, doc, *, type="f64", mutability="fixed"):  # noqa: A002
    # "static": read as numbers by ordinary Python, never inside a CasADi expression.
    param(name, type=type, unit=unit, lo=lo, hi=hi, mutability=mutability, doc=doc,
          kind="static")


# --- Observing and decision loop
_declare("T_refresh", "s", 1.0, 3600.0, "Time between scans the client sends")
_declare("T_sid", "s", 86000.0, 86400.0, "Sidereal day: the period of every relative orbit")
_declare("L_fix", "s", 0.0, 3600.0, "Loop latency without the detector, used as the reference")
_declare("tau", "s", 1.0, 86400.0, "Fire timescale: a latency of tau halves the value")
_declare("q", "1", 0.1, 20.0, "Steepness of the value curve")

# --- Relative orbit
_declare("r_safe", "m", 0.0, 1.0e5, "Minimum radial-normal separation from the client")
_declare("n_max", "1", 1, 8, "Largest formation around one client", type="u8")

# --- Link
_declare("R_side", "m", 0.0, 1.0e6, "Range at which the reference dish closes a side-lobe link")
_declare("d_ref", "m", 0.01, 10.0, "Reference dish diameter")
_declare("phi_block", "rad", 0.0, 3.1415926535897936,
         "Off-axis angle beyond which the client's body blocks the link")
_declare("boresight_tilt", "rad", -1.5707963267948966, 1.5707963267948966,
         "Tilt of the client's raw-link antenna from nadir, positive north")

# --- Receive dish
_declare("d_min", "m", 0.01, 10.0, "Smallest receive dish", mutability="design")
_declare("d_max", "m", 0.01, 10.0, "Largest receive dish", mutability="design")
_declare("mu_0", "kg", 0.0, 100.0, "Antenna mass law, fixed term")
_declare("mu_2", "kg/m^2", 0.0, 100.0, "Antenna mass law, area term (times diameter squared)")

# --- Power system mass
_declare("kappa", "W/m^2", 1.0, 1500.0, "Cycle-average array power per unit area")
_declare("sigma_A", "kg/m^2", 0.0, 50.0, "Solar array mass per unit area")
_declare("sigma_B", "kg/J", 0.0, 1.0e-3, "Battery mass per unit stored energy")
_declare("T_eclipse", "s", 0.0, 7200.0, "Longest GEO eclipse")
_declare("DoD", "1", 0.01, 1.0, "Battery depth of discharge")
_declare("eta_b", "1", 0.01, 1.0, "Battery efficiency")
