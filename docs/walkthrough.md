# Equation-by-Equation and File-by-File Walkthrough

This document bridges the mathematical specification in `docs/model_specification.md` and the Python 3.14 / Mesa 3.5.5 implementation in `src/hidden_dissent/`, `scripts/run_experiments.py`, and `tests/`. Part 1 maps every mathematical equation directly to the exact module, function, and line numbers that implement it. Part 2 walks through the repository file by file.

---

## Part 1: Equation-by-Equation Walkthrough (`model_specification.md` $\to$ Code)

### 1. Initialization ($t = 0$)

In `docs/model_specification.md` Section 2.2, agents are initialized in ascending `node_id` order (`0 .. N - 1`) inside `HiddenDissentModel._initialize` (`src/hidden_dissent/model.py`, lines 176–227):

- **Initial private belief $b_i(0)$:**
  $$b_i(0) = \begin{cases} \operatorname{clip}\!\big(\mathcal{N}(\mu_{b,0}, \sigma_{b,0}^2),\; 0,\; 1\big) & \text{if } \sigma_{b,0} > 0, \\ \operatorname{clip}(\mu_{b,0},\; 0,\; 1) & \text{if } \sigma_{b,0} = 0. \end{cases}$$
  Implemented at `model.py` lines 178–187 (`self.rng.normal(config.init_belief_mean, config.init_belief_std)` clipped to `[0.0, 1.0]`). Inside `OpinionAgent.__init__` (`src/hidden_dissent/agent.py`, lines 51–52), both `self.private_belief` and `self.initial_belief` are set to this draw so $b_i(0)$ stays immutable for Friedkin–Johnsen anchoring.
- **Initial public expression $e_i(0)$:**
  $$e_i(0) = \begin{cases} b_i(0) & \text{if } \mu_{e,0} = \text{None}, \\ \operatorname{clip}\!\big(\mathcal{N}(\mu_{e,0}, \sigma_{e,0}^2),\; 0,\; 1\big) & \text{if } \mu_{e,0} \neq \text{None} \text{ and } \sigma_{e,0} > 0, \\ \operatorname{clip}(\mu_{e,0},\; 0,\; 1) & \text{if } \mu_{e,0} \neq \text{None} \text{ and } \sigma_{e,0} = 0. \end{cases}$$
  Implemented at `model.py` lines 189–202. Setting `init_expression_mean=None` (used in `info_only` and `social_influence`) sets $e_i(0) = b_i(0)$ (truthful initial expression).
- **Initial dissent cost $c_i(0)$:**
  $$c_i(0) = \begin{cases} \max\!\big(0,\; c + \mathcal{N}(0, \sigma_c^2)\big) & \text{if } \sigma_c > 0, \\ c & \text{if } \sigma_c = 0. \end{cases}$$
  Implemented at `model.py` lines 204–213.
- **Data collection at $t = 0$:** `self.datacollector.collect(self)` runs at `model.py` line 244 so step `0` is always recorded before the first `step()` call.

---

### 2. Signal Generation and Within-Step BFS Diffusion

In `docs/model_specification.md` Section 3, signal diffusion runs at the start of `HiddenDissentModel.step()` (`model.py` line 338) via `HiddenDissentModel._diffuse_signals()` (`model.py`, lines 264–305):

1. **No-Information Guard (`model.py`, lines 265–270):**
   Every agent's `received_signals` list is cleared and `self.last_signal_transfers = []`. If `signal_rate == 0.0` or `info_weight == 0.0`, `_diffuse_signals` returns immediately without consuming RNG draws.
2. **Seed Selection (`_select_seed_nodes`, `model.py`, lines 246–262):**
   - `"random"`: `[n for n in nodes if self.rng.random() < rate]`
   - `"hubs"`: `count = max(1, round(rate * len(nodes)))`, sorted by `(-self.graph.degree(n), n)` so degree ties break deterministically by ascending `node_id`.
   - `"fixed"`: returns `[nodes[0]]` if `rate >= 1.0 or self.rng.random() < rate`, else `[]`.
3. **Packet Injection (`model.py`, lines 272–282):**
   $$\sigma_{\text{noise}} = \sigma_{\text{sig}}(1 - q), \qquad s_u = \operatorname{clip}\!\big(v_{\text{true}} + \xi_u,\; 0,\; 1\big).$$
   Computed at lines 273 and 280–282: `noise_std = float(self.config.signal_noise_scale) * (1.0 - q_init)` and `signal_val = float(np.clip(self.config.true_state + xi, 0.0, 1.0))`. The seed node receives `(signal_val, q_init)` directly in `received_signals`.
4. **Within-Step BFS Propagation (`model.py`, lines 284–305):**
   If `ttl > 0` and `q_init > 0.0`, a `collections.deque` runs BFS with a per-packet `visited` set (`{seed_node}`). Neighbors are iterated in `sorted(int(x) for x in self.graph.neighbors(curr))` order for deterministic RNG consumption. For each unvisited neighbor `nbr`, forwarding succeeds with probability `p_tx * q_eff`, sets `q_next = q_eff * delta_hop`, appends `(signal_val, q_next)` to `nbr.received_signals`, appends `(curr, nbr, signal_val, float(q_next))` to `self.last_signal_transfers`, and enqueues `(nbr, hop + 1, q_next)` if `hop < ttl`.
5. **Signal Aggregation (`OpinionAgent._aggregate_signals`, `agent.py`, lines 63–74):**
   Filters `self.received_signals` to `q > 0.0` (`pos_signals`). If empty or `total_q <= 0.0`, returns `(0.0, 0.0, 0.0)`. Otherwise:
   $$\bar{q}_i(t) = \max_{(s, q_{\text{eff}}) \in \mathcal{S}_i^+(t)} q_{\text{eff}}, \qquad \bar{s}_i(t) = \frac{\sum q_{\text{eff}} s}{\sum q_{\text{eff}}}, \qquad w_{\text{info},i}(t) = \lambda_{\text{info}}\,\bar{q}_i(t).$$
   Implemented directly at `agent.py` lines 71–74 (`q_bar`, `s_bar`, `w_info`).

---

### 3. Bounded-Confidence Attention and Private Belief Update

In `docs/model_specification.md` Section 4, private belief updating occurs in `OpinionAgent.compute_next_state()` (`agent.py`, lines 76–148):

1. **Bounded-Confidence Attention Set (`agent.py`, lines 93–112):**
   $$\mathcal{A}_i(t) = \big\{ j \in \mathcal{N}(i) : |e_j(t) - b_i(t)| \le \varepsilon \big\}, \qquad \bar{e}_i^{\text{att}}(t) = \frac{\sum_{j \in \mathcal{A}_i(t)} w_j\, e_j(t)}{\sum_{j \in \mathcal{A}_i(t)} w_j}.$$
   Notice line 98: `abs(float(nbr.public_expression) - self.private_belief) <= eps`. It reads **strictly** `nbr.public_expression`, never `nbr.private_belief`. If `att_neighbors` is non-empty and `att_weight_sum > 0.0`, `w_soc` is set to `float(config.social_influence)`; otherwise `e_att = 0.0` and `w_soc = 0.0`.
2. **Weights (`agent.py`, lines 115–117):**
   $$w_{\text{anchor}} = \lambda_{\text{anchor}}, \qquad w_{\text{self}} = 1 - \lambda_{\text{anchor}}, \qquad W_i(t) = w_{\text{anchor}} + w_{\text{self}} + w_{\text{soc},i}(t) + w_{\text{info},i}(t).$$
   Because `w_anchor + w_self == 1.0`, `w_total >= 1.0` unconditionally.
3. **Canonical Mode `"convex_fj"` (`agent.py`, lines 119–125):**
   $$b_i^{\text{det}}(t+1) = \frac{w_{\text{anchor}}\,b_i(0) + w_{\text{self}}\,b_i(t) + w_{\text{soc},i}(t)\,\bar{e}_i^{\text{att}}(t) + w_{\text{info},i}(t)\,\bar{s}_i(t)}{W_i(t)}.$$
4. **Alternative Mode `"bayesian_log_odds"` (`agent.py`, lines 15–30 and 126–136):**
   $$\operatorname{clip}_\delta(p) = \min(1 - \delta, \max(\delta, p)), \qquad \operatorname{logit}_\delta(p) = \ln\!\left(\frac{\operatorname{clip}_\delta(p)}{1 - \operatorname{clip}_\delta(p)}\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}.$$
   Implemented in `_logit_delta` (`_LOGIT_DELTA = 1e-4`, lines 18–21) and `_expit` (numerically stable piecewise logistic, lines 24–29). Lines 128–135 short-circuit each term (`if w_anchor > 0.0:`, `if w_self > 0.0:`, `if w_soc > 0.0:`, `if w_info > 0.0:`) before calling `_logit_delta`, ensuring zero-weight terms never inject artificial $\operatorname{logit}_\delta(0)$ terms.
5. **Cognitive Noise & Staging (`agent.py`, lines 142–148):**
   If `belief_noise_std > 0.0`, adds `self.model.rng.normal(0.0, noise_std)`, clips to `[0.0, 1.0]`, and writes `self._next_private_belief = b_next` without touching `self.private_belief`.

---

### 4. Public Expression Update and Norm Salience

In `docs/model_specification.md` Section 5, public expression updating runs immediately after `b_next` is staged (`agent.py`, lines 150–170):

1. **Isolated Node Case (`agent.py`, lines 151–158):**
   If `not neighbors` or `norm_weight_sum <= 0.0`, sets `self._next_public_expression = b_next` directly ($e_i(t+1) = b_i(t+1)$).
2. **Full-Neighborhood Norm (`agent.py`, lines 160–166):**
   $$\bar{e}_i^{\text{norm}}(t) = \frac{\sum_{j \in \mathcal{N}(i)} w_j\, e_j(t)}{\sum_{j \in \mathcal{N}(i)} w_j}.$$
   Averages over **all** `neighbors`, not `att_neighbors`.
3. **Norm-Salience Map $g_\gamma(m)$ (`norm_salience`, `src/hidden_dissent/metrics.py`, lines 14–27):**
   $$g_\gamma(m) = \begin{cases} 0 & m \le 0, \\ m & 0 < m < 1 \text{ and } \gamma = 1, \\ \dfrac{m^\gamma}{m^\gamma + (1 - m)^\gamma} & 0 < m < 1 \text{ and } \gamma > 1, \\ 1 & m \ge 1. \end{cases}$$
   Includes underflow guard at lines 25–26 (`if denom <= 0.0: return 1.0 if m >= 0.5 else 0.0`).
4. **Closed-Form Best Response (`agent.py`, lines 167–170):**
   $$e_i(t+1) = \operatorname{clip}\!\left(\frac{b_i(t+1) + c_i(t)\,g_\gamma(\bar{e}_i^{\text{norm}}(t))}{1 + c_i(t)},\; 0,\; 1\right).$$
5. **Synchronous Commit (`commit_next_state`, `agent.py`, lines 172–175):**
   Called after every agent finishes `compute_next_state()` (`model.py` lines 339–340), atomically updating `self.private_belief` and `self.public_expression`.

---

### 5. Network Topologies, Influence Weights, and Shocks

In `docs/model_specification.md` Section 6:

- **Graph Construction (`build_network`, `src/hidden_dissent/network.py`, lines 19–72):**
  - `erdos_renyi` (lines 38–40): `p = min(1.0, avg_degree / max(1, n_agents - 1))`.
  - `watts_strogatz` (lines 41–51): handles `n_agents == 2` as `complete_graph(2)`, enforces even `k` (`k - 1` if odd and `> 1`, else `min(2, n_agents - 1)`), and falls back to `empty_graph` if `k <= 0`.
  - `barabasi_albert` (lines 52–55): `m = min(max(1, round(avg_degree / 2)), n_agents - 1)`.
  - `homophilic_sbm` (lines 56–66): $n_0 = \lfloor N/2 \rfloor$, $n_1 = N - n_0$, $p_{\text{avg}} = \min(1, k / \max(1, N - 1))$, $p_{\text{out}} = p_{\text{avg}}(1 - h)$, $p_{\text{in}} = \min(1, p_{\text{avg}}(1 + h))$.
  - Self-loops are stripped (line 70) and `_assign_blocks` sets `graph.nodes[node]["block"]` (lines 9–16, 71).
- **Influence Weights (`assign_influence_weights`, `network.py`, lines 75–89):**
  `"uniform"` ($1.0$), `"degree"` ($\max(1.0, \deg(i))$), `"lognormal"` ($\max(10^{-3}, \operatorname{LogNormal}(0, 0.75))$).
- **Institutional and Structural Shocks (`HiddenDissentModel._apply_shock`, `model.py`, lines 307–333):**
  Triggered at `step_count == shock_step` (`model.py` lines 341–345):
  - `"dissent_cost"`: multiplies `agent.dissent_cost` by `shock_cost_multiplier` (floored at `0.0`).
  - `"network_rewire"`: passes `{agent.node_id: float(agent.public_expression) for agent in self.agents}` to `rewire_network_step` (`network.py`, lines 92–146)—never `private_belief`—then rebuilds `self.grid = mesa.discrete_space.Network(self.graph, random=self.random, layout=self._layout_pos)` and reassigns `agent.cell = self.grid[agent.node_id]` (`model.py` lines 324–331).

---

### 6. Evaluation Metrics and Nonlinearity Diagnostics

All metrics in `docs/model_specification.md` Section 7 live in `src/hidden_dissent/metrics.py`:

- **`compute_model_metrics(model)` (`metrics.py`, lines 30–73):**
  - `mean_private_belief` (line 49): `np.mean(beliefs)`
  - `mean_public_expression` (line 50): `np.mean(expressions)`
  - `mean_falsification_gap` (line 51): `np.mean(np.abs(expressions - beliefs))`
  - `signed_falsification_bias` (line 52): `mean_e - mean_b`
  - `private_polarization` (line 53): `np.std(beliefs, ddof=0)`
  - `public_polarization` (line 54): `np.std(expressions, ddof=0)`
  - `consensus_index` (line 56): `max(0.0, 1.0 - 4.0 * np.var(expressions, ddof=0))`
  - `hidden_dissent_fraction` (lines 58–61): uses $\operatorname{sgn}_0(x) = +1$ if $x \ge 0$ else $-1$ (`np.where((arr - 0.5) >= 0.0, 1, -1)`), computing `np.mean((b_signs != maj_sign) & (e_signs == maj_sign))`.
  - `signal_transfer_count` (line 72): `float(len(model.last_signal_transfers))`.
- **`bimodality_coefficient(values)` (`metrics.py`, lines 76–92):**
  Returns `0.0` if `arr.size < 4`, `m2 <= 1e-12`, or `g2 + 3.0 <= 0.0`; otherwise computes $(g_1^2 + 1)/(g_2 + 3)$ with `ddof=0` moments.
- **`hysteresis_area(param_values, high_branch, low_branch)` (`metrics.py`, lines 95–109):**
  Sorts `param_values` ascending and integrates `np.abs(hi[order] - lo[order])` via `np.trapezoid` (with `np.trapz` fallback for older NumPy).
- **`cascade_jump_stats(series)` (`metrics.py`, lines 112–127):**
  Computes `max_cascade_velocity` (`max(abs(diff(arr)))`), `total_net_change` (`arr[-1] - arr[0]`), and `peak_step` (`argmax(abs(diff(arr)))`).

---

## Part 2: File-by-File Codebase Walkthrough

### Package Source (`src/hidden_dissent/`)

- **`src/hidden_dissent/__init__.py`** (33 lines)  
  Exports the public scientific API (`SCENARIO_NAMES`, `SimulationConfig`, `get_scenario_config`, `OpinionAgent`, `HiddenDissentModel`, network helpers, and metric functions) in `__all__`. Crucially, it does **not** import `viz.py` or `experiments.py`, keeping headless model runs free of Solara/UI dependencies.

- **`src/hidden_dissent/config.py`** (238 lines)  
  Defines `SCENARIO_NAMES` and valid enum frozensets (`VALID_NETWORK_TYPES`, `VALID_INFLUENCE_MODES`, `VALID_BELIEF_MODES`, `VALID_SIGNAL_SEED_MODES`, `VALID_SHOCK_TYPES`), the frozen dataclass `SimulationConfig` with exhaustive bounds validation in `__post_init__` (lines 63–159), `to_model_kwargs()` (lines 161–165, dropping `steps` since Mesa steps are driven externally), and `get_scenario_config(name)` (lines 168–238) returning the five canonical presets.

- **`src/hidden_dissent/network.py`** (146 lines)  
  Contains `_assign_blocks` (lines 9–16), `build_network` (lines 19–72), `assign_influence_weights` (lines 75–89), and `rewire_network_step` (lines 92–146). `rewire_network_step` takes `public_expressions: dict[int, float]` rather than agent objects or private beliefs, structurally enforcing the non-observability invariant during rewiring.

- **`src/hidden_dissent/agent.py`** (175 lines)  
  Defines `_logit_delta`, `_expit`, and `OpinionAgent(mesa.discrete_space.CellAgent)`. Holds agent state (`node_id`, `private_belief`, `initial_belief`, `public_expression`, `dissent_cost`, `influence_weight`, `stubbornness`, `block`, `received_signals`), stages updates in `_next_private_belief` and `_next_public_expression` during `compute_next_state()`, and writes them atomically in `commit_next_state()`.

- **`src/hidden_dissent/model.py`** (346 lines)  
  Defines `MODEL_METRIC_NAMES`, `_UnsetType`/`_UNSET` (lines 35–42), and `HiddenDissentModel(mesa.Model)` (lines 45–346). Handles scenario + keyword-override resolution in `__init__` (lines 48–127, using `_UNSET` so explicit `None` overrides such as `init_expression_mean=None` or `shock_step=None` are preserved rather than ignored), `from_config` construction (lines 129–138), `_initialize` (lines 140–244, including Mesa 3.5 `Network` grid setup with fixed `spring_layout` positions at lines 153–168 and `DataCollector` setup at lines 229–244), `_select_seed_nodes` (lines 246–262), `_diffuse_signals` (lines 264–305), `_apply_shock` (lines 307–333), and the five-phase `step()` loop (lines 335–346).

- **`src/hidden_dissent/metrics.py`** (127 lines)  
  Pure functional module containing `norm_salience`, `compute_model_metrics`, `bimodality_coefficient`, `hysteresis_area`, and `cascade_jump_stats`. Uses `ddof=0` throughout so $N = 1$ edge cases return `0.0` cleanly without `NaN`.

- **`src/hidden_dissent/experiments.py`** (484 lines)  
  Orchestrates all reproducible batch runs and sweeps:
  - `run_single_experiment(config, seed)` (lines 23–32) and `run_mesa_batch(...)` wrapping `mesa.batch_run(..., rng=...)` (lines 35–55).
  - `_run_condition_seeds` (lines 58–88), collecting both full trajectories and final-step records augmented with `cascade_jump_stats`.
  - `_run_scenarios_suite` (lines 91–122): runs all 5 canonical scenarios plus `institutional_shock_rewire`.
  - `_run_dissent_cost_sweep` (lines 125–146): sweeps `c` in `[0.0 .. 4.0]` for both `gamma=4.0` and `gamma=1.0`.
  - `_run_signal_quality_sweep` (lines 149–164), `_run_social_influence_sweep` (lines 167–191), `_run_network_and_influence_sweeps` (lines 194–246).
  - `_run_sensitivity_2d` (lines 249–273, $7 \times 7$ grid over `dissent_cost` $\times$ `signal_quality`) and `_run_sensitivity_oat` (lines 276–321, $\pm 20\%$ perturbations around `combined`).
  - `_run_ablations_suite` (lines 324–360: `convex_fj` vs. `bayesian_log_odds`, and `gamma=1.0` vs. `4.0`).
  - `_run_hysteresis_suite` (lines 363–405: independent `init_expression_mean=0.90` vs. `0.10` branches across `c` for `gamma=4.0` and `1.0`) and `_compute_nonlinearity_diagnostics` (lines 408–441).
  - `run_all_experiments(output_dir, quick)` (lines 444–484): writes all 12 CSV tables to `output_dir` using seeds `100..104` (`quick=True`) or `100..119` (`quick=False`).

- **`src/hidden_dissent/analysis.py`** (836 lines)  
  Provides `summarize_across_seeds` (lines 17–92, computing mean, sample std with `ddof=1`, median, IQR, and 95% $t$-CI), `compute_oat_sensitivity` (lines 95–170, computing normalized elasticity-style sensitivity), and `generate_all_figures` (lines 774–836), which builds 8 publication-style PNG figures (`fig1_scenarios_trajectories.png` through `fig8_belief_update_ablation.png`) from the CSVs in `results/`.

- **`src/hidden_dissent/viz.py`** (349 lines)  
  Decoupled `SolaraViz` dashboard runnable via `solara run src/hidden_dissent/viz.py`.
  - `_SolaraHiddenDissentModel` (lines 22–41): clears Mesa 3.5's internal `_scenario` object after initialization so string scenario presets survive SolaraViz Reset clicks.
  - `build_model_params` (lines 44–122): exposes a `Select` dropdown for `scenario` and `Slider` controls for core parameters.
  - `observable_agent_portrayal` & `_post_process_space` (lines 130–162): renders the network via `SpaceRenderer(model, backend="matplotlib")` colored solely by `public_expression` and sized by `influence_weight`.
  - `ObserverPrivateVsPublicPanel` (lines 165–238): observer-only scatter + dual histogram explicitly labeled unobservable to agents.
  - `LiveSignalTransfersPanel` (lines 241–304): plots directional arrows for `model.last_signal_transfers`.
  - `create_solara_page` & `page` (lines 307–349): assembles the `SolaraViz` app cleanly even when imported headless.

### CLI Entry Point (`scripts/`)

- **`scripts/run_experiments.py`** (66 lines)  
  Parses `--quick`, `--full` (default), and `--output-dir` (default `results/`), calls `run_all_experiments(...)`, then calls `generate_all_figures(...)`, printing row counts, figure paths, and elapsed wall-clock times.

### Automated Verification Suite (`tests/`)

- **`tests/conftest.py`** (132 lines)  
  Defines `build_custom_graph_model` for exact hand-crafted graph tests plus `star_model`, `ring_model`, `complete_model`, and `scenario_configs` fixtures.
- **`tests/test_math_updates.py`** (376 lines)  
  Verifies hand-calculated `convex_fj` + `norm_salience` steps, end-to-end fixed-seed signal injection, `bayesian_log_odds` short-circuiting at boundary beliefs `{0.0, 1.0}`, `norm_salience` analytical properties, **adversarial privacy invariance** (scrambling neighbors' `private_belief` and `initial_belief` leaves focal agent's step bit-for-bit identical), synchronous agent-order invariance, and metric unit math.
- **`tests/test_limits_and_edges.py`** (330 lines)  
  Tests the zero dissent-cost limit ($c = 0 \implies e = b$), disabled social influence ($\lambda_{\text{soc}} = 0$), no-new-information limit ($\eta = 0$ or $\lambda_{\text{info}} = 0$), pure anchoring ($\lambda_{\text{anchor}} = 1$), isolated singletons, `n_agents = 1`, `signal_quality = 0`, `delta_hop = 0`, `signal_ttl = 0`, `bimodality_coefficient` edge cases, and all 36 `SimulationConfig` validation rejections.
- **`tests/test_reproducibility.py`** (113 lines)  
  Confirms exact bit-for-bit DataFrame and graph identity under `rng=42`, divergence between seeds `42` and `43`, and exact parity between `mesa.batch_run(..., rng=[10, 11])` and standalone `HiddenDissentModel` runs.
- **`tests/test_network_and_scenarios.py`** (233 lines)  
  Tests graph validity across all 4 topologies, `homophilic_sbm` intra-block segregation vs. degree preservation, all 3 `influence_mode` weights, qualitative signatures of all 5 benchmark scenarios, `network_rewire` privacy invariance and state preservation, and $\gamma = 1.0$ collapse vs. $\gamma = 4.0$ hysteresis divergence.
- **`tests/test_viz_decoupling.py`** (87 lines)  
  Uses fresh subprocesses and AST inspection to verify `HiddenDissentModel` never imports `solara`/`viz`, `viz.py` never imports `experiments` or runs sweeps on import, `viz.page` and `model_params` build cleanly headless, and explicit `"observer"` / `"unobservable"` labels exist in `viz.py`.
