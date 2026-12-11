# Formulation

A fleet of identical flybys is placed in formations around its client satellites. Each flyby
receives its client's downlink and runs a fire detector on board. The MILP selects the detector
and its board, the receive dish, and the formation around each client. It maximizes the delivered
value, subject to limits on the payload mass of one flyby and on the number of flybys.

## Sets and data

| Symbol | Meaning | Size or source |
|---|---|---|
| $C$ | Clients | 2, and 1 as a test case |
| $\Theta$ | Operating points: a detector on a board | 3 |
| $\Pi$ | Formations in the catalog, with the empty formation | 98 |
| $K$ | Dish sizes $d_1 < \dots < d_{\lvert K \rvert}$ | 28, from 0.3 m to 1.5 m |
| $w_c$ | Weight of client $c$ | $1 / \lvert C \rvert$ |
| $V_\theta$ | Value with operating point $\theta$ when every scan is received, 0 to 1, from a replay of the 2025 fire season | `data/operating_points.csv` |
| $m_\theta$ | Mass of the board and of the array and battery that power it | `data/operating_points.csv` and `params.csv` |
| $n_\pi$ | Number of flybys in formation $\pi$ | `data/catalog.csv` |
| $g_{\pi k}$ | Value factor: share of the value that formation $\pi$ keeps with dish $d_k$, 0 to 1 | `data/catalog.csv` |
| $a_k$ | Antenna mass with dish $d_k$: a fixed term plus a term in $d_k^2$ | `params.csv` |
| $\bar M$ | Limit on the payload mass of one flyby: board, array, battery and antenna | swept, 1.325 kg to 2 kg |
| $\bar N$ | Limit on the number of flybys | swept, 1 to $4 \lvert C \rvert$ |

`reception.py` gives the equations for $g_{\pi k}$. `catalog.py` gives the rules that select the
formations. Every formation in the catalog keeps the minimum distance from its client, so the MILP
has no separation constraint. The empty formation has no flybys and zero value.

## Variables

| Symbol | Domain | Meaning |
|---|---|---|
| $y_\theta$ | binary | 1 if every flyby carries operating point $\theta$ |
| $z_{c\pi}$ | binary | 1 if formation $\pi$ serves client $c$ |
| $s_k$ | binary, $k < \lvert K \rvert$ | 1 if the dish is between sizes $d_k$ and $d_{k+1}$ |
| $u_{\theta k}$ | $\ge 0$ | Weight on dish size $k$, 0 unless $y_\theta = 1$. The dish diameter is $\sum_{\theta, k} d_k u_{\theta k}$ |
| $\lambda_{c\pi k}$ | $\ge 0$ | Weight on dish size $k$, 0 unless $z_{c\pi} = 1$ |
| $h_{c\theta}$ | $\ge 0$ | Share of the value that client $c$ keeps, 0 unless $y_\theta = 1$ |

## MILP

$$
\begin{align}
\max \quad & \sum_{c} w_c \sum_{\theta} V_\theta\, h_{c\theta} \tag{1} \\
\text{s.t.} \quad
& \sum_{\theta} y_\theta = 1 \tag{2} \\
& \sum_{\pi} z_{c\pi} = 1 && \forall c \tag{3} \\
& \sum_{k < \lvert K \rvert} s_k = 1 \tag{4} \\
& \sum_{\theta} u_{\theta k} \le s_{k-1} + s_k && \forall k \tag{5} \\
& \sum_{k} u_{\theta k} = y_\theta && \forall \theta \tag{6} \\
& \sum_{\pi} \lambda_{c\pi k} = \sum_{\theta} u_{\theta k} && \forall c, k \tag{7} \\
& \sum_{k} \lambda_{c\pi k} = z_{c\pi} && \forall c, \pi \tag{8} \\
& \sum_{\theta} h_{c\theta} = \sum_{\pi} \sum_{k} g_{\pi k}\, \lambda_{c\pi k} && \forall c \tag{9} \\
& h_{c\theta} \le y_\theta && \forall c, \theta \tag{10} \\
& m_\theta\, y_\theta + \sum_{k} a_k\, u_{\theta k} \le \bar M\, y_\theta && \forall \theta \tag{11} \\
& \sum_{c} \sum_{\pi} n_\pi\, z_{c\pi} \le \bar N \tag{12} \\
& \sum_{\pi} n_\pi\, z_{c\pi} \ge \sum_{\pi} n_\pi\, z_{c+1,\pi} && \forall c < \lvert C \rvert \tag{13}
\end{align}
$$

with $s_0 = s_{\lvert K \rvert} = 0$ in (5).

- (2) and (3) select one operating point for the fleet and one formation for each client.
- (4) to (6) interpolate the dish between two adjacent sizes. This is an SOS2 condition on the
  weights, written with binary variables because HiGHS does not support SOS2. All flybys have the
  same dish, so one set of binary variables applies to all clients and formations.
- (7) and (8) are the linear form of $\lambda_{c\pi k} = z_{c\pi} \sum_\theta u_{\theta k}$. The
  selected formation has the weights of the dish, and the other formations have zero weights.
- (9) and (10) assign the share that a client keeps to the selected operating point, so (1)
  contains no product of variables. The share is at most 1, so (10) needs no big-M constant.
- (11) and (12) limit the payload mass of one flyby and the number of flybys.
- (13) removes a symmetry. The clients have the same weight and catalog, so exchanging their
  formations gives an equivalent design.

### Solution time

Three features of the formulation reduce the solution time and do not change the optimum. The
first two tighten the linear relaxation. The third removes equivalent solutions from the search.

1. Dish weights for each operating point. A MILP with weights $u_k$ and one mass limit is also
   correct, but its relaxation can combine two operating points and use the mass saved by the
   lighter one for a larger dish on both.
2. Removal of heavy dishes. If $m_\theta + a_{k-1} \ge \bar M$, the dish cannot reach size $k$, so
   $u_{\theta k} = 0$.
3. Order of the clients, (13).

The times are for 20 cases with two clients ($\bar M$ from 1.4 kg to 1.8 kg, $\bar N$ from 2 to 6)
on one laptop.

| Features | Time, 20 cases | Relaxation bound above the optimum, mean |
|---|---|---|
| None | 74 s | 1.19 % |
| 1 | 31 s | 0.63 % |
| 1 and 2 | 17 s | 0.28 % |
| 1, 2 and 3 | 10 s | 0.28 % |

## Three solves

Many designs have the same value, because flybys and dish area above a certain amount add no
value. Each case is therefore solved three times. The second and third solves add

$$
\begin{align}
& \sum_{c} w_c \sum_{\theta} V_\theta\, h_{c\theta} \ge V^\star - \varepsilon \tag{14} \\
& \sum_{c} \sum_{\pi} n_\pi\, z_{c\pi} \le N^\star \tag{15}
\end{align}
$$

with $\varepsilon = 10^{-6}$.

| Solve | Objective | Constraints |
|---|---|---|
| A | Maximize the value (1). The optimum is $V^\star$. | (2) to (13) |
| B | Minimize the number of flybys, the left side of (12). The optimum is $N^\star$. | (2) to (14) |
| C | Minimize the payload mass, the left side of (11) summed over $\theta$ | (2) to (15) |

The number of flybys has priority over the payload mass because each flyby is a complete
spacecraft. In the reverse order, a limit of 8 flybys gives 8 flybys of 1.62 kg, although 4 flybys
of 1.85 kg deliver the same value.

The default relative gap tolerance of HiGHS is 0.01 %, which is too large for solves B and C. The
tolerance is set to zero.

## Approximations

- Formation grid. The grid has 557,600 formations, and the catalog keeps 97. The others are not
  the best at any dish, so their removal does not change the optimum. On the smallest orbit, half
  the step size increases the best share by at most 0.005 with one flyby and 0.003 with more.
- Interpolation. The share is linear between two dish sizes. For the best formation the error is
  less than 0.015 with one flyby and 0.002 with more. The share of the selected formation is at
  most 0.018 below the best share with one flyby, and 0.004 with more. The value of each reported
  design is also computed at its dish diameter, without interpolation.
- Low estimate of the share. In seven replays of the 2025 season, the computed share is below the
  replayed share by 0.01 to 0.40. The difference is smallest when nearly all the value is kept.
  The model therefore overstates the gain from a larger dish or a second flyby.
- One catalog. Both clients use the catalog and the fire timing of GOES-East. The antenna of
  GOES-West points about 6 degrees farther east. This changes the share of a formation by up to
  0.11, and the best share by up to 0.04 with one flyby and 0.01 with more.

## Verification

The first check is an enumeration. The value does not decrease with dish size, so the best dish for
each operating point is the largest one within the mass limit. The enumeration evaluates all
combinations of operating point and formations, at most $3 \times 98^2$ or about 29,000. It finds
$V^\star$, then $N^\star$, then the lightest payload that keeps both. It uses the same catalog and
the same interpolation as the MILP, so it verifies the model and its code but not the data.

The second check is `gurobi/solve.py`, the same MILP in Pyomo, solved with Gurobi.

HiGHS and the enumeration agree in 238 cases. Gurobi agrees in 36 of these cases.

The catalog and the operating points imply three properties of the results:

- FDCA is never selected. It has the mass of the U-Net on the Jetson board and a lower value.
- Two clients with equal weights can divide the flybys evenly, because each additional flyby raises
  the share of a client by no more than the previous one.
- With 4 flybys or more, a payload mass above 1.85 kg adds no value. At 1.85 kg each pair of flybys
  keeps the full share with the detector of the highest value.

The problem is small, and these properties nearly determine the solution. The MILP does not use
them. A limit on the mass of the whole fleet would invalidate the first step of the enumeration,
because a larger dish would reduce the number of flybys.

## Size

| Clients | Binary variables | Continuous variables | Constraints |
|---|---|---|---|
| 1 | 128 | 2,831 | 168 |
| 2 | 226 | 5,578 | 300 |
