"""
The iterate recorder: ``build(record=True)`` keeps every point the solver visits.

Measured 2026-12-07 on CasADi 3.7.2 and 3.8.1, and pinned below. nlpsol calls
its iteration callback ``iterations + 1`` times, the starting point first.
Each call carries x, f, g and the multipliers in the solver's (scaled) units,
and the last one is the returned solution exactly. Recording leaves the solve
bit-identical. IPOPT moves a guess that sits on a bound inside before its
first call. bonmin and fatrop never call the callback. An exception that
escapes the callback stops the solve without raising, which is why the
recorder swallows its own errors and ``solve()`` raises afterwards.
"""

import pickle

import casadi as ca
import numpy as np
import pytest

from machina.solver import IterateLog, SolverBackend, SolverError

pytestmark = pytest.mark.requires_casadi


def budget(scale_x=1.0, scale_g=1.0, guess=1000.0, **kwargs):
    """Active upper bound on a, two inequalities, one parameter; the guess is interior."""
    b = SolverBackend(verbose=False, **kwargs)
    a = b.add_variable("a", 1, lb=0.0, ub=3000.0, initial_guess=guess, scale=scale_x)
    v = b.add_variable("v", 2, lb=-5.0, ub=5.0, initial_guess=1.0)
    p = b.add_parameter("p", 1, value=1.0)
    b.add_cost((a - 5000.0 * p) ** 2 / 1e6 + (v[0] - 2) ** 2 + (v[1] + 1) ** 2 + v[0] * v[1],
               name="cost")
    b.add_constraint(1e4 * (v[0] + v[1]), lb=1e4, name="sum", scale=scale_g)
    b.add_constraint(a * v[0], ub=4000.0, name="product")
    return b


def budget_g(x):
    """The two constraints of ``budget`` at flat points x, shape (rows, 3) -> (rows, 2)."""
    return np.column_stack([1e4 * (x[:, 1] + x[:, 2]), x[:, 0] * x[:, 1]])


def recorded(**kwargs):
    b = budget(**kwargs)
    b.build(record=True)
    return b, b.solve()


def flat_x(result):
    return np.concatenate([result["a"], result["v"]])


def needs(plugin):
    return pytest.mark.skipif(not ca.has_nlpsol(plugin), reason=f"{plugin} plugin not available")


class TestRecordingIsOptIn:

    def test_a_plain_build_attaches_no_log(self):
        b = budget()
        b.build()
        assert not b.records_iterates
        assert b.solve().iterates is None

    def test_record_true_attaches_a_log_to_every_result(self):
        b, result = recorded()
        assert b.records_iterates
        assert isinstance(result.iterates, IterateLog)
        assert result.iterates.plugin == "ipopt"

    def test_recording_leaves_the_solve_bit_identical(self):
        plain = budget()
        plain.build()
        ref = plain.solve()
        _, result = recorded()
        np.testing.assert_array_equal(flat_x(result), flat_x(ref))
        np.testing.assert_array_equal(result.lam_g, ref.lam_g)
        assert (result.f_opt, result.iterations, result.status) == (
            ref.f_opt, ref.iterations, ref.status)


class TestWhatTheLogHolds:

    def test_one_row_per_iteration_plus_the_starting_point(self):
        _, result = recorded()
        log = result.iterates
        assert result.iterations > 3
        assert len(log) == result.iterations + 1
        assert log.x.shape == (len(log), 3) and log.lam_x.shape == (len(log), 3)
        assert log.g.shape == (len(log), 2) and log.lam_g.shape == (len(log), 2)
        assert log.f.shape == (len(log),)

    def test_the_first_row_is_an_interior_initial_guess(self):
        _, result = recorded()
        np.testing.assert_array_equal(result.iterates.x[0], [1000.0, 1.0, 1.0])
        np.testing.assert_allclose(result.iterates.f[0], 22.0, rtol=1e-14)

    def test_ipopt_moves_a_guess_on_its_bound_inside_before_the_first_row(self):
        """Row 0 is the solver's starting point, which is not always the guess."""
        _, result = recorded(guess=3000.0)
        start = result.iterates.x[0, 0]
        assert 2900.0 < start < 3000.0

    def test_the_last_row_is_the_solution_exactly(self):
        _, result = recorded()
        log = result.iterates
        assert result.success
        np.testing.assert_array_equal(log.x[-1], flat_x(result))
        np.testing.assert_array_equal(log.g[-1], result.g_opt)
        np.testing.assert_array_equal(log.lam_x[-1], result.lam_x)
        np.testing.assert_array_equal(log.lam_g[-1], result.lam_g)
        assert log.f[-1] == result.f_opt

    def test_g_is_the_constraint_vector_at_each_row(self):
        _, result = recorded()
        log = result.iterates
        np.testing.assert_allclose(log.g, budget_g(log.x), rtol=1e-12, atol=1e-9)

    def test_f_is_ipopts_own_objective_trace(self):
        _, result = recorded()
        np.testing.assert_allclose(result.iterates.f, result.stats["iterations"]["obj"],
                                   rtol=1e-14, atol=0.0)

    def test_ipopts_infeasibilities_and_barrier_come_along(self):
        _, result = recorded()
        log = result.iterates
        for series in (log.inf_pr, log.inf_du, log.mu):
            assert series.shape == (len(log),)
            assert np.isfinite(series).all()
        assert log.inf_pr[-1] < 1e-6 and log.inf_du[-1] < 1e-6


class TestPhysicalUnits:

    def test_a_scaled_problem_starts_at_the_guess_and_ends_at_the_result(self):
        b, result = recorded(scale_x=1000.0, scale_g=1e4)
        log = result.iterates
        assert b.is_scaled
        np.testing.assert_allclose(log.x[0], [1000.0, 1.0, 1.0], rtol=1e-14)
        np.testing.assert_array_equal(log.x[-1], flat_x(result))
        np.testing.assert_array_equal(log.g[-1], result.g_opt)
        np.testing.assert_array_equal(log.lam_x[-1], result.lam_x)
        np.testing.assert_array_equal(log.lam_g[-1], result.lam_g)

    def test_every_scaled_row_satisfies_the_physical_constraint_functions(self):
        """x and g are both physical only if g(x), in physical units, reproduces the g rows."""
        _, result = recorded(scale_x=1000.0, scale_g=1e4)
        log = result.iterates
        np.testing.assert_allclose(log.g, budget_g(log.x), rtol=1e-11, atol=1e-8)

    def test_the_scaled_log_ends_where_the_unscaled_one_does(self):
        _, plain = recorded()
        _, scaled = recorded(scale_x=1000.0, scale_g=1e4)
        np.testing.assert_allclose(scaled.iterates.x[-1], plain.iterates.x[-1], rtol=1e-6)
        np.testing.assert_allclose(scaled.iterates.lam_g[-1], plain.iterates.lam_g[-1],
                                   rtol=1e-4, atol=1e-10)


class TestNamedAccess:

    def test_point_has_the_form_of_x_opt(self):
        _, result = recorded()
        last = result.iterates.point(-1)
        assert list(last) == list(result.x_opt)
        for name, value in result.x_opt.items():
            np.testing.assert_array_equal(last[name], value)
        np.testing.assert_array_equal(result.iterates.point(0)["v"], [1.0, 1.0])

    def test_a_matrix_variable_comes_back_in_its_own_shape(self):
        b = SolverBackend(verbose=False)
        m = b.add_variable("m", (2, 3), lb=-5.0, ub=5.0,
                           initial_guess=np.arange(6.0).reshape(2, 3) / 10)
        target = ca.DM(np.arange(6.0).reshape(2, 3))
        b.add_cost(ca.sumsqr(m - target / 3), name="fit")
        b.build(record=True)
        result = b.solve()
        log = result.iterates
        assert log.point(0)["m"].shape == (2, 3)
        np.testing.assert_allclose(log.point(0)["m"], np.arange(6.0).reshape(2, 3) / 10,
                                   rtol=1e-14)
        np.testing.assert_array_equal(log.point(-1)["m"], result["m"])
        assert log.variable("m").shape == (len(log), 6)     # column-major, like the flat x

    def test_point_hands_out_copies(self):
        _, result = recorded()
        log = result.iterates
        log.point(0)["a"][0] = -1.0
        assert log.x[0, 0] == 1000.0

    def test_a_missing_iterate_says_how_many_there_are(self):
        _, result = recorded()
        n = len(result.iterates)
        with pytest.raises(IndexError, match=rf"has {n} iterates, numbered 0 to {n - 1}"):
            result.iterates.point(n)

    def test_variable_constraint_and_multiplier_slice_by_name(self):
        _, result = recorded()
        log = result.iterates
        np.testing.assert_array_equal(log.variable("v"), log.x[:, 1:3])
        np.testing.assert_array_equal(log.constraint("product"), log.g[:, 1:2])
        np.testing.assert_array_equal(log.multiplier("sum"), log.lam_g[:, 0:1])
        np.testing.assert_array_equal(log.constraint("product")[-1],
                                      result.constraint("product").value)

    def test_an_unknown_name_lists_what_exists(self):
        _, result = recorded()
        with pytest.raises(KeyError, match=r"No variable named 'q' in this iterate log.*'a', 'v'"):
            result.iterates.variable("q")
        with pytest.raises(KeyError, match=r"No constraint named 'q'.*'sum', 'product'"):
            result.iterates.constraint("q")


class TestEverySolveGetsItsOwnLog:

    def test_a_second_solve_does_not_touch_the_first_log(self):
        b, first = recorded()
        rows = first.iterates.x.copy()
        second = b.solve(p_val={"p": 0.5})
        assert second.iterates is not first.iterates
        np.testing.assert_array_equal(first.iterates.x, rows)
        assert len(second.iterates) == second.iterations + 1
        np.testing.assert_array_equal(second.iterates.x[-1], flat_x(second))

    def test_a_warm_started_solve_records_through_the_second_solver(self):
        b, base = recorded()
        warm = b.solve(p_val={"p": 1.01}, warm_start=base)
        assert warm.warm_started and b.has_warm_solver
        assert len(warm.iterates) == warm.iterations + 1
        assert len(warm.iterates) < len(base.iterates)
        np.testing.assert_array_equal(warm.iterates.x[-1], flat_x(warm))

    def test_a_cold_solve_after_a_warm_one_still_records(self):
        b, base = recorded()
        b.solve(p_val={"p": 1.01}, warm_start=base)
        cold = b.solve()
        assert not cold.warm_started
        np.testing.assert_array_equal(cold.iterates.x, base.iterates.x)


class TestRebuild:

    def test_rebuild_turns_recording_on_and_off(self):
        b = budget()
        b.build()
        b.rebuild(record=True)
        assert b.records_iterates and b.solve().iterates is not None
        b.rebuild(opts={"ipopt.tol": 1e-9})                  # None keeps it
        assert b.records_iterates and b.solve().iterates is not None
        b.rebuild(record=False)
        assert not b.records_iterates and b.solve().iterates is None

    def test_expand_and_recording_work_together(self):
        _, ref = recorded()
        b = budget()
        b.build({"expand": True}, record=True)
        result = b.solve()
        assert result.success
        assert len(result.iterates) == result.iterations + 1
        np.testing.assert_allclose(result.iterates.x[-1], ref.iterates.x[-1], rtol=1e-9)


class TestPlugins:

    @needs("sqpmethod")
    def test_sqpmethod_records_and_has_no_ipopt_series(self):
        b = budget(solver="sqpmethod")
        b.build(record=True)
        result = b.solve()
        log = result.iterates
        assert result.success and log.plugin == "sqpmethod"
        assert len(log) == result.iterations + 1
        np.testing.assert_array_equal(log.x[0], [1000.0, 1.0, 1.0])
        np.testing.assert_array_equal(log.x[-1], flat_x(result))
        assert log.inf_pr is None and log.inf_du is None and log.mu is None
        assert log.tolerance is None

    def test_ipopt_reports_the_tolerance_it_was_built_with(self):
        _, result = recorded()
        assert result.iterates.tolerance == 1e-8          # the plugin default
        b = budget()
        b.build({"ipopt.tol": 1e-6}, record=True)
        log = b.solve().iterates
        assert log.tolerance == 1e-6
        assert log.inf_pr[-1] <= 1e-6 and log.inf_du[-1] <= 1e-6
        b.rebuild({"ipopt": {"tol": 1e-7}})
        assert b.solve().iterates.tolerance == 1e-7

    @pytest.mark.requires_bonmin
    def test_bonmin_is_refused_because_it_never_calls_back(self):
        b = budget(solver="bonmin")
        with pytest.raises(SolverError, match=r"'bonmin' plugin.*solver='ipopt'"):
            b.build(record=True)

    @needs("fatrop")
    def test_fatrop_is_refused_because_it_never_calls_back(self):
        b = budget(solver="fatrop")
        with pytest.raises(SolverError, match=r"'fatrop' plugin.*record=False"):
            b.build(record=True)

    @needs("fatrop")
    def test_a_refused_build_can_be_repeated_without_recording(self):
        b = budget(solver="fatrop")
        with pytest.raises(SolverError):
            b.build(record=True)
        assert not b.is_built
        b.build()
        assert b.is_built and not b.records_iterates

    def test_rebuilding_onto_a_plugin_that_cannot_record_is_refused(self):
        other = next((name for name in ("fatrop", "bonmin") if ca.has_nlpsol(name)), None)
        if other is None:
            pytest.skip("neither fatrop nor bonmin is available")
        b = budget()
        b.build(record=True)
        with pytest.raises(SolverError, match="cannot record"):
            b.rebuild(solver=other)


class TestSmallProblems:

    def test_no_constraints_and_no_parameters(self):
        b = SolverBackend(verbose=False)
        x = b.add_variable("x", 2, lb=-5.0, ub=5.0, initial_guess=[-1.2, 1.0])
        b.add_cost((1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2, name="rosenbrock")
        b.build(record=True)
        result = b.solve()
        log = result.iterates
        assert result.success and len(log) == result.iterations + 1
        assert log.g.shape == (len(log), 0) and log.lam_g.shape == (len(log), 0)
        np.testing.assert_array_equal(log.x[0], [-1.2, 1.0])
        np.testing.assert_allclose(log.x[-1], [1.0, 1.0], atol=1e-6)
        assert log.f[-1] < 1e-10 < log.f[0]


class TestTheLogIsPlainData:

    def test_the_log_pickles(self):
        _, result = recorded()
        log = result.iterates
        clone = pickle.loads(pickle.dumps(log))
        for name in ("x", "f", "g", "lam_x", "lam_g", "inf_pr", "inf_du", "mu"):
            np.testing.assert_array_equal(getattr(clone, name), getattr(log, name))
        assert clone.x_layout == log.x_layout and clone.g_layout == log.g_layout
        np.testing.assert_array_equal(clone.point(-1)["v"], result["v"])

    def test_a_result_pickles_with_its_log(self):
        _, result = recorded()
        clone = pickle.loads(pickle.dumps(result))
        np.testing.assert_array_equal(clone.iterates.x, result.iterates.x)


class TestARecorderThatFails:
    """An exception that escaped the callback would stop IPOPT with no Python error."""

    def failing_copy(self, monkeypatch, after):
        from machina.solver import recorder

        real = recorder._copy
        calls = {"n": 0}

        def copy(value):
            calls["n"] += 1
            if calls["n"] > after:
                raise MemoryError("no room for another iterate")
            return real(value)

        monkeypatch.setattr(recorder, "_copy", copy)
        return calls

    def test_solve_raises_and_names_the_recorder_and_the_cause(self, monkeypatch):
        b = budget()
        b.build(record=True)
        self.failing_copy(monkeypatch, after=10)             # two complete rows of five fields
        with pytest.raises(SolverError, match=r"iterate recorder.*failed after 2 iterate\(s\).*"
                                              r"MemoryError.*Solve_Succeeded") as caught:
            b.solve()
        assert isinstance(caught.value.__cause__, MemoryError)

    def test_the_solver_is_not_stopped_by_the_failure(self, monkeypatch):
        """The message carries the status the solve reached on its own: it ran to the end."""
        b = budget()
        b.build(record=True)
        self.failing_copy(monkeypatch, after=0)
        with pytest.raises(SolverError, match="Solve_Succeeded"):
            b.solve()
        assert b.stats()["success"]

    def test_the_next_solve_records_again(self, monkeypatch):
        b = budget()
        b.build(record=True)
        with monkeypatch.context() as patched:
            self.failing_copy(patched, after=3)
            with pytest.raises(SolverError):
                b.solve()
        result = b.solve()
        assert len(result.iterates) == result.iterations + 1
