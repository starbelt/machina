"""
The epoch of a problem: one root component that owns ``t = 0``.

A time-aware component does not carry its own clock. It lists ``epoch`` under
``algebraic`` and reads the one value this component produces, so the Earth
under one satellite and the Earth under another are the same Earth, and the
viewer's clock starts where the model's does. The time standard itself is
:mod:`machina.astro.time`.
"""

import casadi as ca
import numpy as np

from machina.astro.time import iso_from_seconds, seconds_from_iso
from machina.model import Component, Declaration, ModelError, Quantity, Role

__all__ = ["Epoch"]


class Epoch(Component):
    """The machina time of a problem's ``t = 0``, on the wire as ``epoch``.

    Place exactly one, at the top level of the component list, outside every
    ``Scope``: a bare ``epoch`` read inside a scope falls back to the root.

    Parameters
    ----------
    iso:
        The epoch as a UTC instant, ``YYYY-MM-DDTHH:MM:SSZ``.
    name:
        Instance suffix. ``None`` gives the component its default name, ``epoch``.

    The value is the PARAMETER ``t0`` [s], so ``solve(values={"t0": ...})``
    re-solves at another epoch and ``result.sensitivity("t0")`` is the
    objective's rate of change with it.
    """

    def __init__(self, iso: str, name: str = None):
        super().__init__(name)
        self.t0 = seconds_from_iso(iso)
        self.iso = iso_from_seconds(self.t0)

    def declare(self) -> Declaration:
        return Declaration(
            quantities=(
                Quantity(
                    "t0", unit="s", role=Role.PARAMETER,
                    doc=f"machina time of t = 0 ({self.iso}): UTC seconds since J2000 noon",
                    default=self.t0,
                    provenance="A", source=f"scenario epoch {self.iso}, chosen"),
            ),
            produces=("epoch",),
        )

    def check_wiring(self, path: str, resolved: dict, producers: dict) -> None:
        """Refuse an epoch that is not the one at the root.

        ``epoch`` is UNIQUE, but that is checked per scoped path: an ``Epoch``
        inside ``Scope("sat")`` would produce ``sat/epoch`` beside the root's
        ``epoch`` without a complaint, and the components in that scope would
        read a different time from everything else.
        """
        if "/" in path:
            scope = path.rpartition("/")[0]
            raise ModelError(
                f"{path}: Epoch is inside scope {scope!r}. A problem has one epoch, at the "
                f"root: move Epoch(...) to the top level of the component list, outside every "
                f"Scope. Components in a scope read it through the bare name 'epoch'."
            )
        others = [p for p in producers if p.rpartition("/")[2] == "epoch" and p != "epoch"]
        if others:
            raise ModelError(
                f"{path}: 'epoch' is also produced at {others} "
                f"(by {[c for p in others for c in producers[p]]}). A problem has one epoch, "
                f"the root Epoch: remove the other producer(s)."
            )

    def build(self, helpers: dict) -> dict:
        t0 = ca.SX.sym("t0")
        return {"g": ca.Function(f"{self.name}_g", [t0], [t0], ["t0"], ["epoch"])}

    def viz_scene(self, path: str, values: dict) -> dict:
        """The scene's clock origin, for ``machina.viz.viewer``: the epoch in both forms.

        Read from ``values`` (the design being drawn), not from the
        constructor, so a re-solve at another ``t0`` is drawn at that time.
        """
        seconds = float(np.asarray(values["epoch"], dtype=float).reshape(-1)[0])
        return {"epoch": {"seconds": seconds, "iso": iso_from_seconds(seconds)}}
