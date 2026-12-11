# Flyby fleet design as a mixed-integer program

A flyby is a small satellite that stays close to a geostationary weather satellite, its client. It
receives the client's raw images and detects wildfires in them with an on-board computer. The
client's body blocks the signal on part of the relative orbit, so several flybys serve one client.

This example designs a fleet of identical flybys for two clients. A mixed-integer linear program
selects the detector and its computer, the dish, and the formation around each client. It
maximizes the value of the received images, subject to limits on the payload mass of one flyby and
on the number of flybys.

This is the final project for AOE 5984, Space Logistics Optimization, at Virginia Tech. The
formulation is in [FORMULATION.md](FORMULATION.md).

## Usage

The example requires Python 3.10 or later. The HiGHS solver is included with CasADi and needs no
license.

```
git clone https://github.com/starbelt/machina
cd machina
python -m pip install -e ".[viz]"
python examples/flyby_fleet/run.py
```

The run takes less than half a minute. It solves one case and prints the design, compares the
result with enumeration and with a saved Gurobi result, solves 12 cases of the sweep, and writes
the figures to `results/flyby_fleet`. The last line of the output is `Every check passed.`

To solve all 224 cases of the sweep, in 3 to 4 minutes:

```
python examples/flyby_fleet/run.py --full
```

To show a design in the browser, with CesiumJS:

```
python examples/flyby_fleet/view.py
```

The page shows the orbits of the flybys relative to their clients, and which flyby receives. It
needs an internet connection. Press Ctrl-C to stop it.

[gurobi/](gurobi/README.md) has the same program in Pyomo, with instructions. Gurobi is optional,
because `run.py` reads saved Gurobi results.

## Files

| File | Contents |
|---|---|
| `run.py` | The complete example |
| `FORMULATION.md` | The mixed-integer program, its approximations and its verification |
| `model.py` | The program in machina components |
| `enumeration.py` | Solution by enumeration, as a check |
| `gurobi/` | The program in Pyomo with Gurobi, as a check |
| `reception.py` | The images that a formation receives, and its value factor |
| `catalog.py` | The formations; writes `data/catalog.csv` |
| `sweep.py`, `figures.py` | The sweep over both limits; write `data/sweep.csv` and the figures |
| `view.py`, `view/` | The browser view of a design |
| `inputs.py`, `parameters.py` | Read and check the data |
| `make_fire_timing.py` | Writes `data/fire_timing.csv`; needs data that are not published |

The tests are in `tests/examples/`. Run them with `python -m pytest tests/examples`, after
`python -m pip install -e ".[dev]"`.

## Data

| File | Contents | Source |
|---|---|---|
| `params.csv` | Masses, power, link and orbit parameters | Given in each row |
| `data/operating_points.csv` | The detectors and computers | Values: a replay of the 2025 fire season. Power and mass: estimates |
| `data/fire_timing.csv` | Share of the season value by the scan in which a fire starts | The same replay |
| `data/replay_scores.csv` | Replays of seven formations, to test the reception model | The same replay |
| `data/catalog.csv` | 97 formations and their value factors | `catalog.py` |
| `data/sweep.csv` | Results of 224 cases | `sweep.py` |

Two parameters with a large effect on the results are assumptions, because the client's antenna
pattern is not public: the range at which a dish receives the client (`R_side`) and the angle
beyond which the client's body blocks the signal (`phi_block`).

## Use of AI

The code was written with Claude Code (Anthropic), and directed and reviewed by the author.
