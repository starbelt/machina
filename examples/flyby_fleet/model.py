"""
The MILP of FORMULATION.md in machina components. Equation numbers refer to that document.

    Detector    the operating point y                   (2)
    Antenna     the dish, s and u                       (4) to (6)
    Client      one per client: z, lambda and h         (3) (7) to (10)
    Fleet       the objective and the limits            (1) (11) to (15)

Six signals connect the components. For example, Detector and Antenna each add to
``payload_mass``, and Fleet limits the sum.

The problem is compiled once. The choice of objective and the limits in (11), (12), (14) and (15)
are parameters that change between the three solves of a case:

    model = FleetModel(catalog, points, p)
    design = model.solve(mass_limit=1.7, flyby_limit=4)
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import casadi as ca
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flyby_fleet.reception import antenna_mass, received, value_factor
from machina.compiler import Problem
from machina.model import Component, Constraint, Cost, Declaration, Quantity, Role, Scope
from machina.model.signals import Aggregation, SignalRegistry

__all__ = ["CLIENTS", "TOLERANCE", "Design", "FleetModel"]

CLIENTS = ("goes_east", "goes_west")
TOLERANCE = 1e-6    # epsilon in (14)


def _signals(points: int, dishes: int) -> SignalRegistry:
    """Signals between the components."""
    signals = SignalRegistry()
    unique = {"aggregation": Aggregation.UNIQUE}
    signals.declare("detector_on", points, "1", doc="1 for the operating point carried", **unique)
    signals.declare("dish_weight", dishes, "1", doc="Weight on each dish size", **unique)
    signals.declare("dish", 1, "m", doc="Dish diameter", **unique)
    signals.declare("payload_mass", points, "kg", aggregation=Aggregation.SUM,
                    doc="Payload mass of one flyby, held by the operating point carried")
    signals.declare("flybys", 1, "1", doc="Flybys that serve a client", **unique)
    signals.declare("value", 1, "1", doc="Value a client receives", **unique)
    return signals


def _binary(name, size, doc):
    return Quantity(name, size, role=Role.DISCRETE, default=0.0, lb=0.0, ub=1.0, doc=doc,
                    provenance="A", source="starting point")


def _weight(name, shape, doc):
    return Quantity(name, shape, role=Role.VARIABLE, default=0.0, lb=0.0, ub=1.0, doc=doc,
                    provenance="A", source="starting point")


def _equal(name, size=1):
    return Constraint(name, size, lb=0.0, ub=0.0)


class Detector(Component):
    """The operating point of the fleet."""

    def __init__(self, points, p):
        super().__init__()
        self.mass = [point.added_mass(p) for point in points]

    def declare(self):
        return Declaration(
            quantities=(_binary("detector", len(self.mass), "y: 1 for the one carried"),),
            produces=("detector_on", "payload_mass"),
            constraints=(_equal("one_detector"),))

    def build(self, helpers):
        y = ca.SX.sym("y", len(self.mass))
        return {
            "g": ca.Function("detector_g", [y], [y, ca.DM(self.mass) * y],
                             ["detector"], ["detector_on", "payload_mass"]),
            "h": ca.Function("detector_h", [y], [ca.sum1(y) - 1.0],                         # (2)
                             ["detector"], ["one_detector"]),
        }


class Antenna(Component):
    """The dish of the fleet, interpolated between two adjacent sizes."""

    def __init__(self, points, dishes, p):
        super().__init__()
        self.points = len(points)
        self.dishes = np.asarray(dishes)
        self.mass = antenna_mass(self.dishes, p)

    def declare(self):
        sizes = len(self.dishes)
        return Declaration(
            algebraic=("detector_on",),
            quantities=(_binary("segment", sizes - 1, "s: 1 for the sizes the dish is between"),
                        _weight("size", (self.points, sizes), "u: weight on each size, held by "
                                                              "the operating point carried")),
            produces=("dish_weight", "dish", "payload_mass"),
            constraints=(_equal("one_segment"), Constraint("neighbors", sizes, lb=0.0),
                         _equal("same_detector", self.points)))

    def build(self, helpers):
        sizes = len(self.dishes)
        s, u = ca.SX.sym("s", sizes - 1), ca.SX.sym("u", self.points, sizes)
        y = ca.SX.sym("y", self.points)
        weight = ca.sum1(u).T
        touching = ca.vertcat(0.0, s) + ca.vertcat(s, 0.0)      # s_(k-1) + s_k
        return {
            "g": ca.Function("antenna_g", [u], [weight, ca.dot(ca.DM(self.dishes), weight),
                                                ca.mtimes(u, ca.DM(self.mass))],
                             ["size"], ["dish_weight", "dish", "payload_mass"]),
            "h": ca.Function("antenna_h", [s, u, y],
                             [ca.sum1(s) - 1.0,                                             # (4)
                              touching - weight,                                            # (5)
                              ca.sum2(u) - y],                                              # (6)
                             ["segment", "size", "detector_on"],
                             ["one_segment", "neighbors", "same_detector"]),
        }


class Client(Component):
    """The formation that serves one client, and the value it delivers."""

    def __init__(self, catalog, points):
        super().__init__()
        self.counts = catalog.counts.astype(float)
        self.share = catalog.values                             # g, formations by dish sizes
        self.value = [point.value for point in points]

    def declare(self):
        formations, sizes = self.share.shape
        points = len(self.value)
        return Declaration(
            algebraic=("detector_on", "dish_weight"),
            quantities=(_binary("formation", formations, "z: 1 for the one that serves"),
                        _weight("mix", (formations, sizes), "lambda: z times u"),
                        _weight("kept", points, "h: share of the value kept")),
            produces=("flybys", "value"),
            constraints=(_equal("one_formation"), _equal("same_dish", sizes),
                         _equal("chosen", formations), _equal("share"),
                         Constraint("held", points, lb=0.0)))

    def build(self, helpers):
        formations, sizes = self.share.shape
        points = len(self.value)
        z, mix = ca.SX.sym("z", formations), ca.SX.sym("mix", formations, sizes)
        h, y, u = ca.SX.sym("h", points), ca.SX.sym("y", points), ca.SX.sym("u", sizes)
        return {
            "g": ca.Function("client_g", [z, h], [ca.dot(ca.DM(self.counts), z),
                                                  ca.dot(ca.DM(self.value), h)],
                             ["formation", "kept"], ["flybys", "value"]),
            "h": ca.Function("client_h", [z, mix, h, y, u],
                             [ca.sum1(z) - 1.0,                                             # (3)
                              ca.sum1(mix).T - u,                                           # (7)
                              ca.sum2(mix) - z,                                             # (8)
                              ca.sum1(h) - ca.dot(ca.DM(self.share), mix),                  # (9)
                              y - h],                                                       # (10)
                             ["formation", "mix", "kept", "detector_on", "dish_weight"],
                             ["one_formation", "same_dish", "chosen", "share", "held"]),
        }


class Fleet(Component):
    """The objective and the limits. The clients have equal weights."""

    def __init__(self, clients, points):
        super().__init__()
        self.clients, self.points = tuple(clients), len(points)

    def declare(self):
        def parameter(name, size, unit, doc):
            return Quantity(name, size, unit=unit, role=Role.PARAMETER, default=0.0, doc=doc,
                            provenance="A", source="set at each solve")

        reads = [(f"{what}_{c}", f"/{c}/{what}") for what in ("value", "flybys")
                 for c in self.clients]
        pairs = len(self.clients) - 1
        order = (Constraint("order", pairs, lb=0.0),) if pairs else ()
        return Declaration(
            algebraic=("detector_on", "payload_mass", *reads),
            quantities=(parameter("mass_limit", 1, "kg", "Payload mass of one flyby, at most"),
                        parameter("flyby_limit", 1, "1", "Flybys, at most"),
                        parameter("value_floor", 1, "1", "Value, at least"),
                        parameter("priority", 3, "1", "1 for what is optimized: the value, "
                                                      "the flybys or the payload mass")),
            constraints=(Constraint("mass", self.points, lb=0.0), Constraint("flybys", lb=0.0),
                         Constraint("value", lb=0.0), *order),
            costs=(Cost("objective"),))

    def build(self, helpers):
        n = len(self.clients)
        values = [ca.SX.sym(f"value_{c}") for c in self.clients]
        counts = [ca.SX.sym(f"flybys_{c}") for c in self.clients]
        reads = [f"value_{c}" for c in self.clients] + [f"flybys_{c}" for c in self.clients]
        y, mass = ca.SX.sym("y", self.points), ca.SX.sym("mass", self.points)
        mass_limit, flyby_limit = ca.SX.sym("mass_limit"), ca.SX.sym("flyby_limit")
        floor, priority = ca.SX.sym("floor"), ca.SX.sym("priority", 3)
        value, flybys = sum(values) / n, sum(counts)
        limits = [mass_limit * y - mass,                                                    # (11)
                  flyby_limit - flybys,                                                     # (12)
                  value - floor]                                                            # (14)
        names = ["mass", "flybys", "value"]
        if n > 1:
            limits.append(ca.vertcat(*counts[:-1]) - ca.vertcat(*counts[1:]))               # (13)
            names.append("order")
        return {
            "h": ca.Function("fleet_h", [y, mass, *values, *counts, mass_limit, flyby_limit,
                                         floor], limits,
                             ["detector_on", "payload_mass", *reads, "mass_limit",
                              "flyby_limit", "value_floor"], names),
            "J": ca.Function("fleet_J", [mass, *values, *counts, priority],
                             [ca.dot(priority, ca.vertcat(-value, flybys, ca.sum1(mass)))],  # (1)
                             ["payload_mass", *reads, "priority"], ["objective"]),
        }


# --- The three solves


@dataclass(frozen=True)
class Design:
    """The solution of one case."""

    mass_limit: float       # [kg]
    flyby_limit: int
    value: float            # V*, from the first solve
    flybys: int             # N*, from the second
    payload_mass: float     # [kg] of one flyby, from the third
    dish: float             # [m]
    detector: object        # the OperatingPoint
    formations: tuple       # of Formation, one per client
    solves: tuple           # the three SolutionResults

    @property
    def seconds(self) -> float:
        """Total solver time of the three solves [s]."""
        return sum(result.t_wall for result in self.solves)

    def exact_value(self, p, weights) -> float:
        """The value at this dish diameter, without interpolation between dish sizes."""
        return self.detector.value * float(np.mean(
            [value_factor(received(f, self.dish, p), weights, p) for f in self.formations]))


class FleetModel:
    """The MILP, compiled once and solved for any limits.

    ``relax=True`` gives the linear relaxation. :meth:`best_value` is then an upper bound on the
    value.
    """

    def __init__(self, catalog, points, p, clients=CLIENTS, *, relax=False):
        self.catalog, self.points, self.clients = catalog, tuple(points), tuple(clients)
        antenna = Antenna(points, catalog.dishes, p)
        self._added = np.array([point.added_mass(p) for point in points])
        self._antenna = antenna.mass
        self.lightest = float(self._added.min() + self._antenna.min())
        self.problem = Problem(
            [Detector(points, p), antenna,
             *(Scope(name, [Client(catalog, points)]) for name in self.clients),
             Fleet(self.clients, points)],
            registry=_signals(len(self.points), len(catalog.dishes)), solver="highs",
            solver_opts={"highs.mip_rel_gap": 0.0}, verbose=False)
        self.problem.compile(discrete_mode="relax" if relax else "native").build()

    def _solve(self, priority, mass_limit, flyby_limit, value_floor=0.0):
        result = self.problem.solve(values={
            "priority": priority, "mass_limit": mass_limit, "flyby_limit": flyby_limit,
            "value_floor": value_floor})
        if not result.success:
            raise RuntimeError(f"HiGHS stopped with {result.status!r} at a mass limit of "
                               f"{mass_limit} kg and {flyby_limit} flybys.")
        return result

    def best_value(self, mass_limit, flyby_limit):
        """The first solve: ``(value, SolutionResult)``."""
        if mass_limit < self.lightest:
            raise ValueError(f"No flyby is as light as {mass_limit} kg; the lightest payload "
                             f"is {self.lightest:.4f} kg.")
        # u = 0 at a size if the next smaller size is too heavy. This tightens the relaxation.
        room = mass_limit - self._added[:, None]
        smaller = np.concatenate([[0.0], self._antenna[:-1]])
        self.problem.set_bounds("size", ub=np.where(smaller < room, 1.0, 0.0))
        result = self._solve([1.0, 0.0, 0.0], mass_limit, flyby_limit)
        return -result.f_opt, result

    def solve(self, mass_limit, flyby_limit) -> Design:
        """Maximize the value, then minimize the flybys, then minimize the payload mass."""
        value, first = self.best_value(mass_limit, flyby_limit)
        floor = value - TOLERANCE
        second = self._solve([0.0, 1.0, 0.0], mass_limit, flyby_limit, floor)
        flybys = round(second.f_opt)
        third = self._solve([0.0, 0.0, 1.0], mass_limit, flybys, floor)

        detector = self.points[int(third["detector"].argmax())]
        chosen = [int(third[f"{name}/formation"].argmax()) for name in self.clients]
        formations = tuple(self.catalog.formations[i] for i in chosen)
        return Design(mass_limit, flyby_limit, value, flybys, third.f_opt,
                      float(third["size"].sum(axis=0) @ self.catalog.dishes), detector, formations,
                      (first, second, third))
