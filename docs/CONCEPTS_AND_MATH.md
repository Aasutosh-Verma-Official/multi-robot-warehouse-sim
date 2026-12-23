# Concepts and Mathematics: Multi-Robot Warehouse Coordination

This document explains every algorithm and mathematical formulation used in `multi-robot-warehouse-sim`. Each section states the core idea, gives the exact equations or algorithmic rule, explains why it works in narrow warehouse aisles, and links it directly to the benchmark numbers.

---

## 1. Warehouse Graph & Shortest-Path Distance Matrix

**Point:** Euclidean (straight-line) distance is misleading inside a shelved warehouse because robots cannot cut through racks.

**Evidence & Formulation:**
The warehouse floor is modeled as a 4-connected undirected grid graph $G = (V, E)$ over $15 \times 11$ cells of size $1.0\text{ m}$, with 56 cells occupied by 12 shelving blocks and $|V| = 109$ navigable cells. From any free cell $u \in V$, Breadth-First Search (BFS) computes exact shortest-path distances $d_G(u, v)$ to all reachable cells in $O(|V| + |E|)$ time.

**Explanation:**
Because every aisle edge has unit length ($1.0\text{ m}$), BFS produces the exact minimum number of steps required to travel around shelving blocks. Caching $d_G(\cdot, \cdot)$ gives both an exact cost matrix for task allocation and an admissible, consistent heuristic for Space-Time A*.

**Link:** Exact graph distances keep both the Hungarian allocator and the low-level MAPF search fast and optimal.

---

## 2. Task Allocation: Hungarian Algorithm vs. Nearest-Neighbor Greedy

**Point:** Assigning robots to orders one-by-one greedily leaves the last robots with long cross-warehouse deadhead trips, whereas the Hungarian algorithm minimizes total fleet travel globally.

**Evidence & Formulation:**
For a wave of $N = 8$ robots at positions $r_1, \dots, r_N$ and $N$ orders $(p_1, g_1), \dots, (p_N, g_N)$, define the $N \times N$ cost matrix:

$$C_{i,j} = d_G(r_i, p_j) + d_G(p_j, g_j)$$

where $d_G(r_i, p_j)$ is the empty **approach (deadhead)** distance and $d_G(p_j, g_j)$ is the loaded delivery leg. We seek a permutation $\pi$ (a one-to-one matching) that minimizes:

$$\min_{\pi} \sum_{i=1}^{N} C_{i, \pi(i)}$$

The **Hungarian algorithm** (Kuhn-Munkres, implemented in `scipy.optimize.linear_sum_assignment`) solves this linear assignment problem to global optimality in $O(N^3)$ time.

**Explanation:**
Notice that $\sum_j d_G(p_j, g_j)$ is constant across all permutations because every order must be delivered. Therefore, minimizing total distance is mathematically equivalent to minimizing total empty deadhead approach distance $\sum_i d_G(r_i, p_{\pi(i)})$. Nearest-neighbor greedy matching assigns robot $0$, then robot $1$, and so on, which can steal a nearby pickup that was the only close task for a later robot.

**Link:** Across the 3-wave benchmark (24 orders), Hungarian matching cut empty deadhead approach distance from `115 m` to `95 m` (**-17.39%**) and reduced mean per-wave workload standard deviation from `3.395 m` to `2.163 m` (**-36.29%**).

---

## 3. Vertex vs. Edge-Swap Conflicts in Multi-Agent Path Finding

**Point:** Preventing two robots from standing on the same cell at the same time is not enough; two robots moving in opposite directions across a single-lane aisle can still pass through each other between discrete ticks.

**Evidence & Formulation:**
Let $\pi_i(t) \in V$ be the discrete cell of robot $i$ at time step $t \in \{0, 1, \dots, T\}$. Two distinct robots $i \neq j$ have:

1. **Vertex conflict** $\langle i, j, v, t \rangle$ if:
   $$\pi_i(t) = \pi_j(t) = v$$
2. **Edge-swap conflict** $\langle i, j, u, v, t \rangle$ if:
   $$\pi_i(t) = u,\; \pi_i(t+1) = v \quad \text{and} \quad \pi_j(t) = v,\; \pi_j(t+1) = u$$

**Explanation:**
In continuous 240 Hz PyBullet physics, a vertex conflict puts two cylindrical AMRs ($r = 0.28\text{ m}$) on the exact same $1.0\text{ m}$ cell center, while an edge-swap conflict drives them head-on at the midpoint between $u$ and $v$. Both cause immediate physical contact and aisle gridlock.

**Link:** Naive Independent A* produced **21 planned space-time conflicts**, which translated into **37 physical robot-robot collisions** and **9 aisle deadlocks** in PyBullet.

---

## 4. Two-Phase Space-Time A*

**Point:** A standard 2D spatial A* search cannot decide when to pause for one step at an intersection to let another robot pass.

**Evidence & Formulation:**
We augment the search state to $(v, \phi, t)$, where:
- $v \in V$ is the current grid cell,
- $\phi \in \{0, 1\}$ is the mission phase ($0$ = heading to pickup $p_i$, $1$ = carrying pallet to dropoff $g_i$),
- $t \in \mathbb{Z}_{\ge 0}$ is the discrete time step.

At each step $t \to t + 1$, the robot may move to any 4-neighbor or **wait** in place ($v \to v$), subject to vertex constraints $(v, t+1)$ and edge constraints $(v, v', t)$. Staying at $p_i$ for one dwell step transitions $\phi: 0 \to 1$ to simulate pallet pickup. The exact single-agent heuristic is:

$$h(v, \phi) = \begin{cases} d_G(v, p_i) + 1 + d_G(p_i, g_i), & \phi = 0 \\ d_G(v, g_i), & \phi = 1 \end{cases}$$

**Explanation:**
Because $h(v, \phi)$ equals the exact shortest unconstrained remaining time, it is both admissible and consistent. When an intersection is blocked at time $t+1$, Space-Time A* automatically weighs waiting one tick versus taking a parallel aisle detour.

**Link:** Prioritized Space-Time A* plans robots one by one into a shared reservation table, reaching **24/24 orders with 0 collisions in 3.40 ms**, though fixed priority ordering adds slight detour overhead (`474.01 m` total distance).

---

## 5. Conflict-Based Search (CBS)

**Point:** Fixed-priority planning can force lower-priority robots into unnecessary detours, whereas Conflict-Based Search resolves conflicts at the fleet level to minimize total fleet cost.

**Evidence & Formulation:**
CBS decouples multi-agent planning into two levels:
- **High-Level Search (Constraint Tree, CT):** Each CT node stores a set of constraints $\mathcal{C}$, individual paths $\{\pi_i\}$, and total Sum-of-Costs $\text{SOC} = \sum_{i=1}^N (|\pi_i| - 1)$. Nodes are popped in best-first order of $(\text{SOC}, \text{num\_conflicts})$.
- **Branching Rule:** If the popped node has no conflicts, its joint plan is optimal and returned. Otherwise, take the earliest conflict between agents $a$ and $b$ and create two child nodes:
  - Child 1 adds the vertex or edge constraint to agent $a$ and replans **only** agent $a$ with low-level Space-Time A*.
  - Child 2 adds the corresponding constraint to agent $b$ and replans **only** agent $b$.

**Explanation:**
Because CBS replans only one agent per branch and searches in non-decreasing order of Sum-of-Costs, it discovers which robot can yield or detour with the smallest global penalty instead of blindly forcing lower-priority robots to take the long way around.

**Link:** On the 3-wave benchmark, CBS explored 483 high-level nodes in `308.04 ms` total, achieving **24/24 orders, 0 collisions, 0 deadlocks**, and cutting total fleet travel to **468.12 m** (shorter than Prioritized Space-Time A*'s `474.01 m`).

---

## 6. Continuous-Time Trajectory Tracking & Reciprocal Separation Shield

**Point:** Discrete grid plans guarantee conflict-free cell transitions, but physical robots moving at 240 Hz need smooth acceleration profiles and a continuous-time safety margin during tight turns.

**Evidence & Formulation:**
Between consecutive discrete waypoints $\mathbf{p}_k$ and $\mathbf{p}_{k+1}$ over step duration $\Delta t = 0.80\text{ s}$, let $u = (t - t_k) / \Delta t \in [0, 1]$. We interpolate with a quintic minimum-jerk polynomial:

$$s(u) = 10u^3 - 15u^4 + 6u^5, \qquad \dot{s}(u) = \frac{30u^2 - 60u^3 + 30u^4}{\Delta t}$$

giving reference position $\mathbf{p}_{\text{des}}(t) = \mathbf{p}_k + s(u)(\mathbf{p}_{k+1} - \mathbf{p}_k)$ and feedforward velocity $\mathbf{v}_{\text{ff}}(t) = \dot{s}(u)(\mathbf{p}_{k+1} - \mathbf{p}_k)$.

Each robot tracks its reference with proportional feedback $\mathbf{v}_{i,\text{cmd}} = \mathbf{v}_{\text{ff}} + k_p (\mathbf{p}_{\text{des}} - \mathbf{p}_i)$. In the CBS stack, a **Reciprocal Separation Safety Shield** checks every pair $(i, j)$ at 240 Hz: whenever center-to-center separation $d_{ij} = \|\mathbf{p}_i - \mathbf{p}_j\| < d_{\text{safe}} = 0.72\text{ m}$, both robots apply equal-and-opposite outward velocity damping:

$$\Delta \mathbf{v}_i = +k_{\text{rep}}(d_{\text{safe}} - d_{ij}) \frac{\mathbf{p}_i - \mathbf{p}_j}{d_{ij}}, \qquad \Delta \mathbf{v}_j = -\Delta \mathbf{v}_i$$

**Explanation:**
Minimum-jerk interpolation starts and ends each grid step with zero acceleration, preventing jerky wheel slip at corners. The reciprocal separation shield acts as a continuous-time safety layer on top of discrete CBS, maintaining extra breathing room when two AMRs pass through adjacent cells simultaneously.

**Link:** Pairing CBS with the separation safety shield lifted minimum pairwise surface clearance across the entire 58.02 s PyBullet run to **13.12 cm** (vs. `12.29 cm` for Prioritized ST-A* and `0.00 cm` for Naive A*).
