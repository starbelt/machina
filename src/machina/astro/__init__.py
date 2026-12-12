"""
machina.astro -- orbital mechanics pack.

Modified equinoctial elements, orbit geometry, formation relative motion,
antenna-beam geometry, one time standard and the coverage components built on
them. Importing this package declares its frames (``eci``, ``ecef``,
``lvlh``) and signals into the default signal registry and registers its
factories:

* the eight ``transform.*`` of :mod:`~machina.astro.transforms`;
* the four ``geometry.*`` of :mod:`~machina.astro.geometry`;
* ``cost.smooth_coverage`` (:mod:`~machina.astro.coverage`);
* ``transform.roe_to_rtn``, ``transform.formation_to_rtn``,
  ``geometry.rn_min_separation`` and ``util.synodic_period``
  (:mod:`~machina.astro.relative`: period-matched formation about a
  near-circular, near-equatorial chief, and the synodic period of two
  circular orbits);
* ``geometry.off_axis_angle``, ``cost.smooth_in_cone`` and
  ``cost.mean_beam_duty`` (:mod:`~machina.astro.beam`: antenna-cone geometry).
* ``util.gmst`` and ``transform.eci_to_ecef`` (:mod:`~machina.astro.time`: machina
  time, the conversions to and from a UTC instant, and the Earth-fixed frame).

Components: :class:`SingleSatCoverage` (snapshot geometry, no time),
:class:`Epoch` (the problem's ``t = 0``, on the wire as ``epoch``) and
:class:`SiteCoverage` (coverage of a site over a window of time).

``import machina`` never imports it, so nothing in the core depends on an orbit
existing.
"""

from machina.astro import coverage, geometry, signals, transforms  # noqa: F401

# isort: split
# Phase 4c modules, appended so the Phase 3 factories keep registering first.
from machina.astro import beam, relative, time  # noqa: F401
from machina.astro.components.single_sat_coverage import SingleSatCoverage

# isort: split
# The time-aware components, appended.
from machina.astro.components.epoch import Epoch
from machina.astro.components.site_coverage import SiteCoverage

__all__ = ["signals", "SingleSatCoverage", "Epoch", "SiteCoverage"]
