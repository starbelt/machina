# The MILP in Pyomo, solved with Gurobi

`solve.py` solves the MILP of [FORMULATION.md](../FORMULATION.md) with Pyomo and Gurobi, as a check
on the machina model. It reads the same data files and shares no code with that model. It does not
need machina or CasADi.

From this folder:

```
conda env create -f environment.yml
conda activate flyby-fleet
python solve.py
```

This solves the 36 cases of `results.csv` in about half a minute. To solve one case:

```
python solve.py --mass 1.7 --flybys 4
```

The MILP has 5,804 variables, and Gurobi solves at most 2,000 without a license. An academic
license is sufficient. HiGHS solves the same model without a license, but takes longer:

```
python solve.py --solver highs
```
