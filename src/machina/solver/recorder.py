"""
The iteration callback behind ``SolverBackend.build(record=True)``.

``nlpsol`` calls the object given as its ``iteration_callback`` option once
per iteration with the solver's current point. Measured 2026-12-07 on a toy
NLP, with CasADi 3.7.2 (Python 3.12) and 3.8.1 (Python 3.10) alike:

* It is called ``iterations + 1`` times: the starting point, then once per
  iteration. The last call carries the returned solution exactly.
* It receives ``x``, ``f``, ``g``, ``lam_x`` and ``lam_g`` in the solver's own
  (scaled) units, and ``g`` is the constraint vector at that ``x``. ``lam_p``
  is not delivered: it reads 0 in every call.
* IPOPT's starting point is the initial guess only when the guess is off its
  bounds. A guess on a bound comes back moved 1 % inside (``bound_push``).
* Recording does not change the solve: the solution is bit-identical with and
  without it, and ``expand=True`` still works.
* IPOPT and sqpmethod call it. bonmin and fatrop accept the option and never
  do (``PluginSpec.iteration_callback`` records which is which).
* An exception that leaves ``eval`` stops the solve: IPOPT returns
  ``User_Requested_Stop`` with ``success`` False, CasADi prints a warning, and
  no Python exception reaches the caller. So ``eval`` below only copies,
  keeps whatever went wrong and always tells the solver to go on;
  ``SolverBackend.solve()`` raises afterwards when copying failed.
"""

import casadi as ca
import numpy as np

# What is kept from each call, in this order. lam_p is left out (see above).
FIELDS = ('x', 'f', 'g', 'lam_x', 'lam_g')


def _copy(value) -> np.ndarray:
    """One callback argument as a flat array of its own."""
    return np.array(value.full(), dtype=float).reshape(-1)


class IterateRecorder(ca.Callback):
    """
    Collects the solver's iterates. One recorder serves both ``nlpsol`` objects
    of a backend (cold and warm); ``reset()`` empties it before each solve.

    ``rows`` holds one tuple of flat arrays per call, in ``FIELDS`` order and
    in the solver's units. ``error`` is the exception that stopped the
    recording, or ``None``.

    The backend must keep a reference to this object for as long as the
    ``nlpsol`` objects exist: CasADi does not keep the Python side alive.
    """

    def __init__(self, n_x: int, n_g: int, n_p: int):
        ca.Callback.__init__(self)
        self._sizes = {'x': n_x, 'f': 1, 'g': n_g, 'lam_x': n_x, 'lam_g': n_g, 'lam_p': n_p}
        names = ca.nlpsol_out()
        self._picks = tuple(names.index(name) for name in FIELDS)
        self.rows: list = []
        self.error = None
        # construct() asks the get_* methods below, so it comes last.
        self.construct('machina_iterates', {})

    def reset(self) -> None:
        self.rows = []
        self.error = None

    # --- the signature nlpsol expects: its own outputs in, one flag out -------------------

    def get_n_in(self):
        return ca.nlpsol_n_out()

    def get_n_out(self):
        return 1

    def get_name_in(self, i):
        return ca.nlpsol_out(i)

    def get_name_out(self, i):
        return 'ret'

    def get_sparsity_in(self, i):
        return ca.Sparsity.dense(self._sizes[ca.nlpsol_out(i)], 1)

    def eval(self, arg):
        if self.error is None:
            try:
                self.rows.append(tuple(_copy(arg[i]) for i in self._picks))
            except Exception as error:
                # Nothing may leave this method (see the module docstring). Stop recording
                # and let the solve finish; solve() reports the failure.
                self.error = error
        return [0]          # 0: carry on
