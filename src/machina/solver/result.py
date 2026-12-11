from dataclasses import dataclass, field

import numpy as np

from .errors import SolverError


@dataclass(frozen=True, eq=False)
class ConstraintValue:
    """One named constraint at the solution, in physical units."""

    name: str
    value: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    # CasADi convention: positive when the upper bound is active, negative
    # when the lower bound is active. For a budget ``g <= limit`` the
    # multiplier is the marginal change of the optimal objective per unit of
    # extra limit, with the sign flipped.
    multiplier: np.ndarray
    active: np.ndarray      # bool per row: value sits on a finite bound

    @property
    def violation(self) -> np.ndarray:
        return np.maximum(0.0, np.maximum(self.lb - self.value, self.value - self.ub))


def _entry(layout: tuple, name: str, kind: str, where: str):
    for entry in layout:
        if entry.name == name:
            return entry
    raise KeyError(
        f"No {kind} named '{name}' in this {where}. "
        f"Available: {[e.name for e in layout]}"
    )


def _natural(flat: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return flat.reshape(shape, order='F') if shape[1] > 1 else flat


@dataclass(eq=False)
class IterateLog:
    """
    Every point the solver visited during one ``solve()``, in physical units.

    A backend built with ``build(record=True)`` attaches one of these to each
    result as ``result.iterates``. Row ``k`` of every array belongs to iterate
    ``k``; there are ``iterations + 1`` rows, because row 0 is the point the
    solver started from. Like the result itself, the log holds plain numpy
    arrays and can be pickled.

    What the rows are (measured, see ``machina.solver.recorder``):

    * Row 0 is the solver's starting point. For IPOPT that is the initial
      guess only when the guess is off its bounds; a guess that sits on a
      bound is moved slightly inside before the first iteration.
    * For a solve that converged, the last row is the solution: it equals
      ``x_opt``, ``f_opt``, ``g_opt``, ``lam_x`` and ``lam_g`` exactly.
    * ``g`` is the constraint vector evaluated at that row's ``x``.
    * There is no ``lam_p`` per iterate: the solver only reports it at the end
      (``result.lam_p``).

    ``inf_pr``, ``inf_du`` and ``mu`` are IPOPT's own primal infeasibility,
    dual infeasibility and barrier parameter per iterate, as IPOPT reports
    them: in the units the solver works in, which are the scaled ones when the
    problem is scaled. They are ``None`` for a plugin that does not report
    them.

    ``tolerance`` is the convergence tolerance the solver was built with
    (IPOPT's ``tol``): the level ``inf_pr`` and ``inf_du`` have to come under.
    IPOPT's own stopping test divides the dual infeasibility by a scaling
    factor of 1 or more first, so the two series say how far the solve is from
    done, not the exact iteration it stops at. ``None`` for a plugin without
    one such number.
    """

    # Decision vector per iterate, shape (iterates, n_x), laid out like the
    # flat x vector (see ``x_layout``; matrix variables are column-major).
    x: np.ndarray

    # Objective per iterate, shape (iterates,).
    f: np.ndarray

    # Constraint vector per iterate, shape (iterates, n_g).
    g: np.ndarray

    # Multipliers on the variable bounds and on the constraints per iterate,
    # shapes (iterates, n_x) and (iterates, n_g), CasADi's sign convention.
    lam_x: np.ndarray
    lam_g: np.ndarray

    # Flat-vector layouts (tuples of LayoutEntry) for x and g.
    x_layout: tuple = ()
    g_layout: tuple = ()

    inf_pr: np.ndarray | None = None
    inf_du: np.ndarray | None = None
    mu: np.ndarray | None = None

    # The solver's convergence tolerance, or None (see the class docstring).
    tolerance: float | None = None

    # nlpsol plugin that produced these iterates.
    plugin: str = ""

    def __len__(self) -> int:
        """Number of iterates: the solver's iteration count plus one."""
        return int(self.f.shape[0])

    def _row(self, k: int) -> int:
        n = len(self)
        if not -n <= k < n:
            raise IndexError(
                f"Iterate {k} does not exist: this log has {n} iterates, "
                f"numbered 0 to {n - 1}."
            )
        return k % n

    def point(self, k: int) -> dict[str, np.ndarray]:
        """
        Iterate ``k`` as ``{variable name: value}``, each value in the
        variable's own shape: the same form as ``result.x_opt``. Negative
        ``k`` counts from the end, so ``point(-1)`` is the last iterate.
        """
        row = self.x[self._row(k)]
        return {entry.name: _natural(row[entry.slice].copy(), entry.shape)
                for entry in self.x_layout}

    def variable(self, name: str) -> np.ndarray:
        """
        One variable across the iterates, shape (iterates, elements). A matrix
        variable is flattened column-major, as in the flat x vector.
        """
        entry = _entry(self.x_layout, name, 'variable', 'iterate log')
        return self.x[:, entry.slice]

    def constraint(self, name: str) -> np.ndarray:
        """One named constraint across the iterates, shape (iterates, rows)."""
        entry = _entry(self.g_layout, name, 'constraint', 'iterate log')
        return self.g[:, entry.slice]

    def multiplier(self, name: str) -> np.ndarray:
        """The multipliers of one named constraint, shape (iterates, rows)."""
        entry = _entry(self.g_layout, name, 'constraint', 'iterate log')
        return self.lam_g[:, entry.slice]


@dataclass
class SolutionResult:
    """
    Structured output from a single ``SolverBackend.solve()`` call.

    All numeric fields are plain numpy arrays in **physical units**: when the
    backend scales variables or constraints, values and multipliers are
    converted back before they land here. Callers never need to interact with
    CasADi types after the solve returns, and a result can be pickled.

    Named variable values are the primary access point. Use dict-style indexing
    (``result['sma']``) as a shorthand for ``result.x_opt['sma']``.

    Lagrange multipliers
    --------------------
    ``lam_x`` and ``lam_g`` are the dual variables for variable bounds and
    constraints respectively. A nonzero value at index i indicates that bound
    or constraint is active at the solution. These are the warm-start seeds
    for a subsequent solve on a nearby problem (``solve(warm_start=result)``).
    Use ``constraint(name)`` and ``bound_multiplier(name)`` for named access.
    A mixed-integer solve (bonmin, highs) returns NaN multipliers: duals are not
    defined for it. ``g_opt`` is still populated.

    ``lam_p`` is CasADi's multiplier on the parameter vector. With CasADi's
    Lagrangian convention it equals **minus** the sensitivity of the optimal
    objective: ``d f* / d p = -lam_p`` (checked against finite differences in
    the test suite). CasADi computes it by default (``calc_lam_p``); it is
    ``None`` when no parameters were registered. Use ``sensitivity(name)``,
    which applies the sign, for named access.

    Field ordering note
    -------------------
    Every field from ``lam_p`` onward carries a default, so the positional
    construction ``SolutionResult(success, x_opt, f_opt, g_opt, lam_x, lam_g,
    stats, raw_sol)`` keeps working.
    """

    # Whether the solver converged: ``bool(stats['success'])``, which every
    # nlpsol plugin provides. For IPOPT this is True for 'Solve_Succeeded' and
    # 'Solved_To_Acceptable_Level'. Check this before using x_opt.
    success: bool

    # Optimal values for each registered decision variable, keyed by the name
    # supplied to add_variable(). Vector variables are 1-D arrays of length n;
    # matrix variables are (rows, cols) arrays.
    x_opt: dict[str, np.ndarray]

    # Optimal objective value, as a Python float.
    f_opt: float

    # Constraint vector values at the optimum. Length equals the total number
    # of constraint rows across all add_constraint() calls.
    g_opt: np.ndarray

    # Lagrange multipliers for variable bounds (lbx/ubx). Length equals the
    # total number of decision variable elements across all add_variable() calls.
    lam_x: np.ndarray

    # Lagrange multipliers for constraints (lbg/ubg). Length equals len(g_opt).
    lam_g: np.ndarray

    # Raw solver statistics dict from CasADi (solver.stats()). Contents depend
    # on the plugin; 'return_status', 'success' and 'iter_count' are common.
    stats: dict

    # CasADi-style solution dict (keys: 'x', 'f', 'g', 'lam_x', 'lam_g',
    # 'lam_p') in physical units, usable with SolverBackend.extract().
    raw_sol: dict

    # CasADi's parameter multipliers: lam_p = -(d f* / d p). None when no
    # parameters were registered. See sensitivity().
    lam_p: np.ndarray | None = None

    # The plugin's own return status, as a string (fatrop reports an int).
    status: str = ""

    # CasADi's plugin-independent status: 'SOLVER_RET_SUCCESS',
    # 'SOLVER_RET_LIMITED' (iteration or time limit) or 'SOLVER_RET_UNKNOWN'.
    unified_status: str = ""

    # nlpsol plugin that produced this result.
    plugin: str = ""

    # Parameter values used for this solve, by name.
    p_opt: dict[str, np.ndarray] = field(default_factory=dict)

    # Names of discrete variables that were solved as continuous because the
    # backend was built with discrete_mode='relax'. Empty otherwise.
    relaxed_discrete: tuple[str, ...] = ()

    iterations: int | None = None

    # Wall-clock seconds spent inside the solver call.
    t_wall: float | None = None

    # True when this solve ran on the warm-start solver (duals were supplied).
    warm_started: bool = False

    # Value of each cost term as it enters the objective (weight applied), by
    # name. Sums to f_opt.
    cost_terms: dict[str, float] = field(default_factory=dict)

    # Constraint bounds used for this solve, flat, parallel to g_opt.
    lbg: np.ndarray | None = None
    ubg: np.ndarray | None = None

    # Flat-vector layouts (tuples of LayoutEntry) for x, p and g.
    x_layout: tuple = ()
    p_layout: tuple = ()
    g_layout: tuple = ()

    # Every point the solver visited, when the backend was built with
    # build(record=True); None otherwise.
    iterates: IterateLog | None = None

    # For a mixed-integer solve with HiGHS, None otherwise. ``mip_bound`` is a
    # proven bound: no solution has a lower objective. ``mip_gap`` is how far f_opt
    # is above it, relative to |f_opt|: 0 at a proven optimum, inf when no solution
    # was found. A solve stopped by a limit has success False, and a finite gap
    # then says that x_opt is the best solution found so far.
    mip_bound: float | None = None
    mip_gap: float | None = None

    def __getitem__(self, name: str) -> np.ndarray:
        """Shorthand for ``result.x_opt[name]``."""
        return self.x_opt[name]

    # ------------------------------------------------------------------
    # Named access
    # ------------------------------------------------------------------

    @staticmethod
    def _find(layout: tuple, name: str, kind: str):
        return _entry(layout, name, kind, 'result')

    @staticmethod
    def _natural(flat: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        return _natural(flat, shape)

    def constraint(self, name: str, tol: float = 1e-6) -> ConstraintValue:
        """
        Value, bounds, multiplier and activity of one named constraint.

        A row is active when its value lies within ``tol * max(1, |bound|)``
        of a finite bound.
        """
        entry = self._find(self.g_layout, name, 'constraint')
        sl = entry.slice
        value, lb, ub = self.g_opt[sl], self.lbg[sl], self.ubg[sl]
        with np.errstate(invalid='ignore'):
            at_lb = np.isfinite(lb) & (value <= lb + tol * np.maximum(1.0, np.abs(lb)))
            at_ub = np.isfinite(ub) & (value >= ub - tol * np.maximum(1.0, np.abs(ub)))
        return ConstraintValue(name=name, value=value, lb=lb, ub=ub,
                               multiplier=self.lam_g[sl], active=at_lb | at_ub)

    def bound_multiplier(self, name: str) -> np.ndarray:
        """Multipliers on a variable's bounds (slice of ``lam_x``), in its shape."""
        entry = self._find(self.x_layout, name, 'variable')
        return self._natural(self.lam_x[entry.slice], entry.shape)

    def sensitivity(self, name: str) -> np.ndarray:
        """
        d f* / d p for one named parameter, in the parameter's shape.

        This is ``-lam_p``: the first-order change of the optimal objective per
        unit change of the parameter, valid while the active set holds.

        Raises ``SolverError`` when the solver does not report it: no
        mixed-integer solve does, and HiGHS never does.
        """
        entry = self._find(self.p_layout, name, 'parameter')
        lam_p = self.lam_p[entry.slice]
        if np.isnan(lam_p).any():
            raise SolverError(
                f"The '{self.plugin}' solver did not report the sensitivity to '{name}'. "
                f"Solve again with another value of '{name}' and compare the objectives."
            )
        return -self._natural(lam_p, entry.shape)

    @property
    def max_constraint_violation(self) -> float:
        """Largest violation of ``lbg <= g <= ubg``; 0.0 without constraints."""
        if self.lbg is None or self.g_opt.size == 0:
            return 0.0
        return float(np.max(np.maximum(0.0, np.maximum(self.lbg - self.g_opt,
                                                       self.g_opt - self.ubg))))
