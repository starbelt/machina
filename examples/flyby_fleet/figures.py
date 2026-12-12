"""
Make the figures and the tables of the report from the data files.

    python examples/flyby_fleet/figures.py                  into results/flyby_fleet
    python examples/flyby_fleet/figures.py --out FOLDER
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flyby_fleet import catalog
from flyby_fleet.inputs import DATA, load_fire_timing, load_operating_points, load_params
from flyby_fleet.reception import Formation, received, scans_per_orbit, value_factor
from flyby_fleet.sweep import load_sweep

__all__ = ["value_curves", "design_map", "value_table", "design_table", "replay_table",
           "point_table", "save"]

# Color, marker and name of each detector. No design has FDCA.
DETECTORS = {"unet-coral": ("#257de0", "o", "U-Net on the Coral board"),
             "unet-jetson": ("#f47230", "s", "U-Net on the Jetson board")}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                     "pdf.fonttype": 42})


def _title(ax, text, pad):
    ax.set_title(text, loc="left", fontsize=10, fontweight="bold", pad=pad)


def value_curves(rows, flyby_limits=(2, 3, 4, 6)):
    """Value against the payload limit, one line for each flyby limit."""
    fig, ax = plt.subplots(figsize=(6.5, 3.9))
    for limit in flyby_limits:
        line = [row for row in rows if row["flyby_limit"] == limit]
        x = [row["mass_limit_kg"] for row in line]
        y = [row["value"] for row in line]
        for i in range(1, len(line)):
            color = DETECTORS[line[i]["detector"]][0]
            ax.plot(x[i - 1:i + 1], y[i - 1:i + 1], color=color, lw=2, solid_capstyle="round")
        for name, (color, marker, _) in DETECTORS.items():
            at = [i for i, row in enumerate(line) if row["detector"] == name and i % 2]
            ax.plot([x[i] for i in at], [y[i] for i in at], marker, color=color, ms=6,
                    mec="white", mew=1)
        ax.annotate(f"{limit} flybys", (x[0], y[0]), (-8, 0), textcoords="offset points",
                    ha="right", va="center")
    for color, marker, name in DETECTORS.values():
        ax.plot([], [], color=color, marker=marker, lw=2, ms=6, mec="white", mew=1, label=name)
    ax.legend(frameon=False, loc="lower right")
    ax.set(xlim=(1.2, 2.02), ylim=(0.55, 0.82), xlabel="Limit on the payload mass of one flyby (kg)",
           ylabel="Value, 0 to 1")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    _title(ax, "Best value, by the limits on payload mass and on flybys", 8)
    fig.tight_layout()
    return fig


def design_map(rows, mass_limits=tuple(i / 100 for i in range(135, 201, 5))):
    """The best design for each pair of limits: the detector as color, the dish as text."""
    cell = {(row["mass_limit_kg"], row["flyby_limit"]): row for row in rows}
    limits = sorted({row["flyby_limit"] for row in rows})
    fig, ax = plt.subplots(figsize=(6.5, 3.9))
    for i, mass in enumerate(mass_limits):
        for limit in limits:
            row = cell[mass, limit]
            fewer = row["flybys"] < limit
            ax.add_patch(plt.Rectangle((i - 0.47, limit - 0.46), 0.94, 0.92, lw=0,
                                       color=DETECTORS[row["detector"]][0],
                                       alpha=0.12 if fewer else 0.38))
            ax.text(i, limit, f"use {row['flybys']}" if fewer else f"{100 * row['dish_m']:.0f} cm",
                    ha="center", va="center", fontsize=7.5, color=MUTED if fewer else INK)
    for color, _, name in DETECTORS.values():
        ax.add_patch(plt.Rectangle((0, 0), 0, 0, lw=0, color=color, alpha=0.38, label=name))
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.985), ncols=2,
              borderaxespad=0.0, handlelength=1.0, handleheight=1.0)
    ax.set(xlim=(-0.5, len(mass_limits) - 0.5), ylim=(limits[0] - 0.5, limits[-1] + 0.5),
           xticks=range(len(mass_limits)), yticks=limits,
           xlabel="Limit on the payload mass of one flyby (kg)", ylabel="Limit on flybys")
    ax.set_xticklabels([f"{mass:.2f}" for mass in mass_limits])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    _title(ax, "Best design: the detector and the dish diameter", 22)
    fig.tight_layout()
    return fig


def _table(columns, header, rows, groups="") -> str:
    """A LaTeX table (booktabs). ``groups`` is a line above the header."""
    lines = [" & ".join(row) + r" \\" for row in rows]
    return "\n".join([rf"\begin{{tabular}}{{{columns}}}", r"\toprule" + groups, " & ".join(header) + r" \\",
                      r"\midrule", *lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def value_table(rows, mass_limits=(1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0),
                flyby_limits=(2, 3, 4, 6)) -> str:
    """The best values. Bold marks the Jetson board."""
    cell = {(row["mass_limit_kg"], row["flyby_limit"]): row for row in rows}

    def value(mass, limit):
        row = cell[mass, limit]
        text = f"{row['value']:.3f}"
        return rf"\textbf{{{text}}}" if row["detector"] == "unet-jetson" else text

    return _table("r" * (1 + len(flyby_limits)),
                  ["Payload limit (kg)", *(f"{n} flybys" for n in flyby_limits)],
                  [[f"{mass:.1f}", *(value(mass, n) for n in flyby_limits)]
                   for mass in mass_limits])


# Cases of the design table: payload limit [kg] and flyby limit.
CASES = ((1.4, 2), (1.4, 4), (1.4, 6), (1.6, 2), (1.6, 4), (1.65, 6), (1.7, 4), (1.85, 4))


def design_table(rows, cases=CASES) -> str:
    """The designs of selected cases, with angles in degrees. In each case, both clients have the
    same formation.
    """
    p, formations = load_params(), catalog.load().formations
    points = {point.name: point for point in load_operating_points(p)}
    cell = {(row["mass_limit_kg"], row["flyby_limit"]): row for row in rows}

    def angle(radians):
        return "--" if radians is None else f"{math.degrees(radians):.0f}"

    lines = []
    for mass, limit in cases:
        row = cell[mass, limit]
        first, second = (formations[int(i)] for i in row["formations"].split("+"))
        if first != second:
            raise ValueError(f"figures.py: the clients of case {mass} kg, {limit} flybys have "
                             f"different formations. Remove the case from CASES.")
        lines.append([
            f"{mass:g}", str(limit), points[row["detector"]].board.split()[0],
            f"{row['dish_m']:.4g}", f"{row['payload_mass_kg']:.3f}", str(first.n),
            f"${first.rho_lam / 1e3:g}$", angle(first.psi), angle(first.x0),
            angle(first.step if first.n > 1 else None),
            str(received(first, row["dish_m"], p).sum()), f"{row['value']:.3f}"])
    return _table("rrlrrrrrrrrr", [
        "Mass (kg)", "Flybys", "Board", "Dish (m)", "Mass (kg)", "$n$", r"$\rho_\lambda$ (km)",
        r"$\psi$", "$x_0$", "Spacing", "Scans", "Value"], lines,
        groups=r" \multicolumn{2}{c}{Limits} & \multicolumn{3}{c}{Flyby} & "
               r"\multicolumn{5}{c}{Formation around each client} & & \\ "
               r"\cmidrule(lr){1-2} \cmidrule(lr){3-5} \cmidrule(lr){6-10}")


def replay_table() -> str:
    """The share of the value in seven replays of the season, and the share that the model gives."""
    p = load_params()
    weights = load_fire_timing(scans_per_orbit(p))
    lines = []
    with open(DATA / "replay_scores.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            formation = Formation(
                n=int(row["n"]), rho_e=float(row["rho_e_m"]), rho_i=float(row["rho_i_m"]),
                psi=float(row["psi_rad"]), rho_lam=float(row["rho_lam_m"]),
                x0=float(row["x0_rad"]))
            dish, replay = float(row["dish_m"]), float(row["replay_share"])
            model = value_factor(received(formation, dish, p), weights, p)
            lines.append((replay, [
                row["n"], f"{dish:.1f}", f"{formation.rho_lam / 1e3:.0f}",
                f"{abs(math.degrees(formation.x0)):.0f}", f"{replay:.2f}", f"{model:.2f}",
                f"${model - replay:+.2f}$"]))
    lines.sort(key=lambda line: -line[0])
    return _table("rrrrrrr", ["Flybys", "Dish (m)", r"$\rho_\lambda$ (km)", r"$x_0$ (deg)",
                              "Replay", "Model", "Difference"], [line for _, line in lines])


def point_table() -> str:
    """The operating points."""
    p = load_params()
    return _table("llrrrrr", ["Detector", "Board", "$V_\\theta$", "Time (s)", "Power (W)",
                              "Board mass (kg)", r"$m_\theta$ (kg)"],
                  [[f"{point.detector.split(' (')[0]}, {point.precision}", point.board,
                    f"{point.value:.3f}", f"{point.detect_time:g}", f"{point.power:g}",
                    f"{point.module_mass:g}", f"{point.added_mass(p):.3f}"]
                   for point in load_operating_points(p)])


def save(out) -> None:
    """Write the figures as PDF and PNG, and the tables as LaTeX."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_sweep()
    for draw in (value_curves, design_map):
        fig = draw(rows)
        for suffix in ("pdf", "png"):
            fig.savefig(out / f"{draw.__name__}.{suffix}", dpi=200)
        plt.close(fig)
    for name, table in (("value", value_table(rows)), ("design", design_table(rows)),
                        ("replay", replay_table()), ("point", point_table())):
        (out / f"{name}_table.tex").write_text(
            f"% Written by examples/flyby_fleet/figures.py in machina.\n{table}", encoding="utf-8")
    print(f"The figures (.pdf, .png) and the tables (.tex) are in\n{out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", type=Path, default=Path("results") / "flyby_fleet")
    save(parser.parse_args().out)


if __name__ == "__main__":
    main()
