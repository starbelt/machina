# Formulation

A fleet of identical flybys is placed in formations around its client satellites. Each flyby
listens to its client's downlink and runs a fire detector on board. The MILP chooses the detector
and its board, the receive dish, and the formation around each client. It maximizes the value
delivered, with limits on the mass of one flyby and on the number of flybys.

## Sets and data

| Symbol | Meaning | Size or source |
|---|---|---|
| $C$ | Clients | 2, and 1 as a test case |
| $\Theta$ | Operating points: a detector on a board | 3 |
| $\Pi$ | Formations in the catalog, with the empty formation | 364 |
| $K$ | Dish sizes $d_1 < \dots < d_{\lvert K \rvert}$ | 20, from 0.3 m to 1.5 m |
| $w_c$ | Weight of client $c$; the weights sum to 1 | chosen |
| $V_\theta$ | Value when every scan is received | `data/operating_points.csv` |
| $m_\theta$ | Mass of the board and of the array and battery that power it | `data/operating_points.csv` |
| $n_\pi$ | Number of flybys in formation $\pi$ | `data/catalog.csv` |
| $g_{\pi k}$ | Share of the value that formation $\pi$ keeps with dish $d_k$ | `data/catalog.csv` |
| $a_k$ | Antenna mass at dish $d_k$: $\mu_0 + \mu_2 d_k^2$ | `params.csv` |
| $\bar M$, $\bar N$ | Limits on the mass of one flyby and on the number of flybys | swept |

`reception.py` states how $g_{\pi k}$ is computed, and `catalog.py` how the formations are chosen.
Every formation in the catalog keeps the minimum distance from its client, so the MILP has no
separation constraint. The empty formation has no flybys and is worth nothing.

## Variables

| Symbol | Domain | Meaning |
|---|---|---|
| $y_\theta$ | binary | 1 if every flyby carries operating point $\theta$ |
| $z_{c\pi}$ | binary | 1 if formation $\pi$ serves client $c$ |
| $s_k$ | binary, $k < \lvert K \rvert$ | 1 if the dish is between sizes $d_k$ and $d_{k+1}$ |
| $\mu_k$ | $\ge 0$ | Weight on dish size $k$. The dish diameter is $\sum_k d_k \mu_k$ |
| $\lambda_{c\pi k}$ | $\ge 0$ | Weight on dish size $k$ in formation $\pi$ of client $c$ |
| $g_{c\theta}$ | $\ge 0$ | Share of the value that client $c$ keeps, held by operating point $\theta$ |

## MILP

$$
\begin{align}
\max \quad & \sum_{c} w_c \sum_{\theta} V_\theta\, g_{c\theta} \tag{1} \\
\text{s.t.} \quad
& \sum_{\theta} y_\theta = 1 \tag{2} \\
& \sum_{\pi} z_{c\pi} = 1 && \forall c \tag{3} \\
& \sum_{k < \lvert K \rvert} s_k = 1 \tag{4} \\
& \mu_k \le s_{k-1} + s_k && \forall k \tag{5} \\
& \sum_{\pi} \lambda_{c\pi k} = \mu_k && \forall c, k \tag{6} \\
& \sum_{k} \lambda_{c\pi k} = z_{c\pi} && \forall c, \pi \tag{7} \\
& \sum_{\theta} g_{c\theta} = \sum_{\pi} \sum_{k} g_{\pi k}\, \lambda_{c\pi k} && \forall c \tag{8} \\
& g_{c\theta} \le y_\theta && \forall c, \theta \tag{9} \\
& \sum_{\theta} m_\theta\, y_\theta + \sum_{k} a_k\, \mu_k \le \bar M \tag{10} \\
& \sum_{c} \sum_{\pi} n_\pi\, z_{c\pi} \le \bar N \tag{11}
\end{align}
$$

with $s_0 = s_{\lvert K \rvert} = 0$ in (5).

- **(2), (3)** One operating point for the fleet. One formation for each client.
- **(4), (5)** The dish. At most two weights are nonzero and they are neighbors, so the value is
  read from the straight line between two dish sizes. This is an SOS2 condition on $\mu$, written
  with binaries because HiGHS has no SOS2. All flybys have the same dish, so one set of binaries
  is enough for all clients and formations.
- **(6), (7)** These make $\lambda_{c\pi k} = z_{c\pi}\, \mu_k$ without the product: the chosen
  formation takes the weights of the dish and every other formation takes none. They also make
  the weights $\mu$ sum to 1.
- **(8), (9)** These make the value $V_\theta$ times the share kept, without the product of $y$ and
  $g$: only the chosen operating point can hold a share. The share is never more than 1, so (9)
  needs no big-M constant.
- **(10), (11)** The limits: the mass of one flyby and the number of flybys.

## Two solves

Many designs give the same value, because a dish larger than needed adds mass and no value. So
each case is solved twice: first for the best value $V^\star$ from (1) to (11), then for the
lightest flyby, the left side of (10), with the value held at $V^\star - 10^{-6}$ or more. HiGHS
stops by default when it is within 0.01 % of the optimum, which is not close enough for this, so
that tolerance is set to zero.

## What is approximate

- The formations are a grid. Formations that cannot improve the optimum are removed, which is
  exact: 191,880 formations are tried and 363 are kept.
- The value between two dish sizes is interpolated. For the best formation this is wrong by less
  than 0.01.
- Both clients use the catalog of GOES-East. The antenna of GOES-West points about 6 degrees
  farther east, which changes the value factor of a formation by at most 0.06. Both clients also
  have the fire timing of GOES-East.

## Checking the answer by enumeration

With this catalog the optimum can also be found by trying every combination. A larger dish is
never worth less, so for each operating point the best dish is the largest that the mass limit
allows. The clients then share only the flyby limit, which leaves at most $3 \times 364^2$, about
400,000 combinations. The enumeration is therefore an independent check of the MILP.

## Size

| Clients | Binary variables | Continuous variables | Constraints |
|---|---|---|---|
| 1 | 386 | 7,303 | 413 |
| 2 | 750 | 14,586 | 802 |
