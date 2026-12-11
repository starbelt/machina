"""
Draw the figures and the table of the report from data/sweep.csv.

    python examples/flyby_fleet/figures.py                  into results/flyby_fleet
    python examples/flyby_fleet/figures.py --out FOLDER
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flyby_fleet.sweep import load_sweep

__all__ = ["value_curves", "design_map", "value_table", "save"]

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


def value_table(rows, mass_limits=(1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0),
                flyby_limits=(2, 3, 4, 6)) -> str:
    """The best values as a LaTeX table (booktabs). Bold marks the Jetson board."""
    cell = {(row["mass_limit_kg"], row["flyby_limit"]): row for row in rows}

    def value(mass, limit):
        row = cell[mass, limit]
        text = f"{row['value']:.3f}"
        return rf"\textbf{{{text}}}" if row["detector"] == "unet-jetson" else text

    return "\n".join([
        r"\begin{tabular}{r" + "r" * len(flyby_limits) + "}",
        r"\toprule",
        r"Payload limit (kg) & " + " & ".join(f"{n} flybys" for n in flyby_limits) + r" \\",
        r"\midrule",
        *(f"{mass:.1f} & " + " & ".join(value(mass, n) for n in flyby_limits) + r" \\"
          for mass in mass_limits),
        r"\bottomrule",
        r"\end{tabular}"]) + "\n"


def save(out) -> None:
    """Write the figures as PDF and PNG, and the table as LaTeX."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_sweep()
    for draw in (value_curves, design_map):
        fig = draw(rows)
        for suffix in ("pdf", "png"):
            fig.savefig(out / f"{draw.__name__}.{suffix}", dpi=200)
        plt.close(fig)
    (out / "value_table.tex").write_text(value_table(rows), encoding="utf-8")
    print(f"value_curves and design_map (.pdf, .png) and value_table.tex are in\n{out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", type=Path, default=Path("results") / "flyby_fleet")
    save(parser.parse_args().out)


if __name__ == "__main__":
    main()
