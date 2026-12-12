"""
HiGHS: linear and mixed-integer linear problems.

CasADi loads HiGHS through ``qpsol``, which linearizes whatever it is given and reports the
linear copy as solved. So half of this file is about what the backend must refuse, and the other
half about numbers with a known answer.
"""

import itertools

import casadi as ca
import numpy as np
import pytest

from machina.compiler import Problem
from machina.model import Component, Constraint, Cost, Declaration, Quantity, Role
from machina.solver import SolverBackend, SolverError

pytestmark = [pytest.mark.requires_casadi, pytest.mark.requires_highs]

VALUE = [5.0, 4.0, 3.0]
MASS = [2.0, 3.0, 1.0]


def knapsack(limit=5.0, *, constant=0.0, discrete=True, mass_scale=1.0, **kwargs):
    """Pick the most valuable items whose mass stays within ``limit``, a parameter.

    At 5 the best pick is items 0 and 1, worth 9; at 3 it is items 0 and 2, worth 8.
    """
    b = SolverBackend(solver=kwargs.pop("solver", "highs"), verbose=False, **kwargs)
    pick = b.add_variable("pick", 3, lb=0, ub=1, discrete=discrete)
    cap = b.add_parameter("limit", 1, value=limit)
    b.add_cost(constant - ca.dot(ca.DM(VALUE), pick), name="value")
    b.add_constraint(ca.dot(ca.DM(MASS), pick) - cap, ub=0, name="mass", scale=mass_scale)
    return b


def solved(b, **kwargs):
    b.build()
    return b.solve(**kwargs)


class TestMixedIntegerSolve:

    def test_a_knapsack(self):
        res = solved(knapsack())
        assert res.success and res.status == "Optimal" and res.plugin == "highs"
        np.testing.assert_allclose(res["pick"], [1, 1, 0], atol=1e-9)
        np.testing.assert_allclose(res.f_opt, -9.0, rtol=1e-12)
        np.testing.assert_allclose(res.constraint("mass").value, [0.0], atol=1e-9)

    @pytest.mark.parametrize("seed", range(6))
    def test_it_finds_what_full_enumeration_finds(self, seed):
        rng = np.random.default_rng(seed)
        n, rows = 9, 3
        value = rng.integers(1, 30, n).astype(float)
        weight = rng.integers(1, 20, (rows, n)).astype(float)
        limit = np.floor(0.4 * weight.sum(axis=1))

        b = SolverBackend(solver="highs", verbose=False)
        x = b.add_variable("x", n, lb=0, ub=1, discrete=True)
        b.add_cost(-ca.dot(ca.DM(value), x))
        b.add_constraint(ca.DM(weight) @ x, ub=limit, name="limits")
        res = solved(b)

        picks = np.array(list(itertools.product((0.0, 1.0), repeat=n)))
        feasible = picks[(picks @ weight.T <= limit).all(axis=1)]
        np.testing.assert_allclose(res.f_opt, -(feasible @ value).max(), rtol=1e-9)
        assert res.mip_gap <= 1e-9

    def test_a_parameter_changes_without_a_rebuild(self):
        b = knapsack(5.0)
        b.build()
        assert b.solve().f_opt == pytest.approx(-9.0)
        assert b.solve({"limit": 3.0}).f_opt == pytest.approx(-8.0)

    def test_only_the_flagged_elements_are_integer(self):
        b = SolverBackend(solver="highs", verbose=False)
        x = b.add_variable("x", 2, lb=0, ub=10, discrete=[True, False])
        b.add_cost(-ca.sum1(x))
        b.add_constraint(2 * x, ub=5, name="cap")
        np.testing.assert_allclose(solved(b)["x"], [2.0, 2.5], atol=1e-9)

    def test_a_scaled_constraint_gives_the_same_answer(self):
        res = solved(knapsack(3.0, mass_scale=1e3))
        np.testing.assert_allclose(res["pick"], [1, 0, 1], atol=1e-9)
        np.testing.assert_allclose(res.constraint("mass").value, [0.0], atol=1e-9)

    def test_without_constraints(self):
        b = SolverBackend(solver="highs", verbose=False)
        x = b.add_variable("x", 2, lb=0, ub=3.5, discrete=True)
        b.add_cost(-ca.sum1(x))
        np.testing.assert_allclose(solved(b)["x"], [3.0, 3.0], atol=1e-9)

    def test_relaxed_first_then_native(self):
        """One registered problem, two solves: HiGHS takes over from IPOPT."""
        b = knapsack(solver="ipopt", solver_opts={"ipopt.tol": 1e-9})
        b.build(discrete_mode="relax")
        relaxed = b.solve()
        b.rebuild(solver="highs", discrete_mode="native")
        res = b.solve(warm_start=relaxed)
        assert relaxed.relaxed_discrete == ("pick",) and res.relaxed_discrete == ()
        assert res.f_opt == pytest.approx(-9.0)
        assert relaxed.f_opt <= res.f_opt + 1e-6

    def test_quiet_mode_prints_nothing(self, capfd):
        solved(knapsack())
        out, err = capfd.readouterr()
        assert out == "" and err == ""


class TestBoundAndGap:

    def test_a_proven_optimum_has_no_gap(self):
        res = solved(knapsack())
        np.testing.assert_allclose(res.mip_bound, res.f_opt, rtol=1e-9)
        assert res.mip_gap <= 1e-9

    def test_a_constant_in_the_objective_is_in_the_bound(self):
        """HiGHS's own bound leaves it out."""
        res = solved(knapsack(constant=100.0))
        assert res.stats["mip_dual_bound"] == pytest.approx(-9.0)
        np.testing.assert_allclose([res.f_opt, res.mip_bound], [91.0, 91.0], rtol=1e-9)
        assert res.mip_gap <= 1e-9

    def test_a_solve_stopped_early_keeps_its_best_solution_and_says_how_far_it_is(self):
        rng = np.random.default_rng(0)
        n, rows = 60, 40
        b = SolverBackend(solver="highs", verbose=False, solver_opts={"highs.mip_max_nodes": 1})
        x = b.add_variable("x", n, lb=0, ub=1, discrete=True)
        b.add_cost(-ca.dot(ca.DM(rng.integers(1, 60, n).astype(float)), x))
        b.add_constraint(ca.DM(rng.integers(1, 60, (rows, n)).astype(float)) @ x, ub=600)
        res = solved(b)
        assert not res.success
        assert res.mip_bound < res.f_opt < 0.0
        assert 0.0 < res.mip_gap < 0.2
        np.testing.assert_allclose(res.mip_gap, (res.f_opt - res.mip_bound) / -res.f_opt)
        assert res.max_constraint_violation <= 1e-6

    def test_an_infeasible_problem_has_no_solution(self):
        res = solved(knapsack(-1.0))
        assert not res.success and res.status == "Infeasible"
        assert res.mip_gap == np.inf

    def test_other_solvers_report_neither(self):
        res = solved(knapsack(solver="ipopt", discrete=False))
        assert res.mip_bound is None and res.mip_gap is None


class TestMultipliers:

    def test_an_integer_solve_has_none(self):
        """HiGHS itself reports zeros, which would read as 'no constraint is active'."""
        res = solved(knapsack())
        assert np.isnan(res.lam_x).all() and np.isnan(res.lam_g).all()
        assert np.isnan(res.constraint("mass").multiplier).all()

    def test_asking_for_a_sensitivity_is_an_error(self):
        with pytest.raises(SolverError, match="'limit'"):
            solved(knapsack()).sensitivity("limit")

    def test_they_do_not_seed_the_next_solve(self):
        b = knapsack()
        b.build()
        assert not b.solve(warm_start=b.solve()).warm_started

    def test_a_linear_program_has_them(self):
        """At a mass limit of 4, item 1 is the one cut: 4/3 of value per unit of mass."""
        res = solved(knapsack(4.0, discrete=False))
        np.testing.assert_allclose(res["pick"], [1, 1 / 3, 1], atol=1e-9)
        np.testing.assert_allclose(res.constraint("mass").multiplier, [4 / 3], rtol=1e-9)
        assert res.mip_gap is None and res.iterations is None


class TestRefusals:

    def nonlinear(self, cost=None, constraint=None):
        b = SolverBackend(solver="highs", verbose=False)
        x = b.add_variable("x", 2, lb=0, ub=10, initial_guess=1.0, discrete=True)
        b.add_cost(-ca.sum1(x), name="plain")
        b.add_constraint(ca.sum1(x), ub=5, name="fine")
        if cost is not None:
            b.add_cost(cost(x), name="curved")
        if constraint is not None:
            b.add_constraint(constraint(x), ub=3, name="bent")
        return b

    @pytest.mark.parametrize("bent", (lambda x: ca.dot(x, x), lambda x: x[0] * x[1],
                                      lambda x: ca.fmax(x[0], 2.0), lambda x: ca.exp(x[1])))
    def test_a_nonlinear_constraint_is_named(self, bent):
        with pytest.raises(SolverError, match="constraint 'bent'") as err:
            self.nonlinear(constraint=bent).build()
        assert "fine" not in str(err.value)

    def test_a_nonlinear_cost_is_named(self):
        with pytest.raises(SolverError, match="cost 'curved'") as err:
            self.nonlinear(cost=ca.sumsqr).build()
        assert "plain" not in str(err.value)

    def test_a_step_function_is_caught_at_the_solution(self):
        """Its derivative is zero, so it looks constant until the solution is checked."""
        b = self.nonlinear(cost=lambda x: 7.0 * ca.floor(x[0] / 3))
        b.build()
        with pytest.raises(SolverError, match="step function"):
            b.solve()

    def test_a_product_with_a_parameter_is_linear(self):
        """Also inside a function and under scaling, which is how components are built."""
        x, p = ca.SX.sym("x", 2), ca.SX.sym("p", 2)
        fn = ca.Function("mass", [x, p], [x[0] * p[0] + x[1] / p[1]])
        b = SolverBackend(solver="highs", verbose=False)
        n = b.add_variable("n", 1, lb=0, ub=9, discrete=True)
        m = b.add_variable("m", 1, lb=0, ub=900, scale=100.0)
        k = b.add_parameter("k", 2, value=[3.0, 0.5])
        b.add_cost(-fn(ca.vertcat(n, m), k), name="mass")
        b.add_constraint(k[0] * n + m, ub=100.5, name="cap")
        res = solved(b)
        np.testing.assert_allclose([res["n"][0], res["m"][0]], [0.0, 100.5], atol=1e-6)

    def test_iterates_cannot_be_recorded(self):
        with pytest.raises(SolverError, match="record"):
            knapsack().build(record=True)

    def test_the_message_for_a_continuous_solver_names_highs(self):
        with pytest.raises(SolverError, match="highs"):
            knapsack(solver="ipopt").build()

    def test_an_option_of_another_solver(self):
        with pytest.raises(SolverError, match="ipopt.tol"):
            knapsack(solver_opts={"ipopt.tol": 1e-8}).build()


class Items(Component):
    """The knapsack as a component."""

    def declare(self):
        return Declaration(
            quantities=(
                Quantity("pick", 3, lb=0.0, ub=1.0, default=0.0, role=Role.DISCRETE,
                         provenance="A", source="fixture"),
                Quantity("limit", lb=0.0, default=5.0, role=Role.PARAMETER,
                         provenance="A", source="fixture"),
            ),
            constraints=(Constraint("mass", lb=0.0),),
            costs=(Cost("value"),),
        )

    def build(self, helpers):
        pick, limit = ca.SX.sym("pick", 3), ca.SX.sym("limit")
        return {
            "h": ca.Function("items_h", [pick, limit], [limit - ca.dot(ca.DM(MASS), pick)],
                             ["pick", "limit"], ["mass"]),
            "J": ca.Function("items_J", [pick], [-ca.dot(ca.DM(VALUE), pick)],
                             ["pick"], ["value"]),
        }


class TestThroughAProblem:

    def test_a_discrete_component_is_solved_and_solved_again(self):
        problem = Problem([Items()], solver="highs", verbose=False).compile().build()
        result = problem.solve()
        np.testing.assert_allclose(result["pick"], [1, 1, 0], atol=1e-9)
        assert result.mip_gap <= 1e-9
        result = problem.solve(values={"limit": 3.0})
        np.testing.assert_allclose(result["pick"], [1, 0, 1], atol=1e-9)
