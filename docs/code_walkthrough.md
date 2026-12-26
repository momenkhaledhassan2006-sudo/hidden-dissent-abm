# Python Code Walkthrough: Architecture, Mesa, NetworkX, and Data Flow

This walkthrough explains how the Python codebase is organised, what each module and class does, how **Mesa** and **NetworkX** divide responsibilities, what happens inside a single simulation step, and how data flows from individual agents to CSV tables and PNG figures.

---

## 1. Mesa's Role vs. NetworkX's Role

Two core libraries power the simulation, and keeping their roles distinct makes the code much easier to understand:

| Library | Responsibility in `hidden_dissent` | Key Objects Used |
|---|---|---|
| **NetworkX** (`networkx`) | Builds and stores the **social graph topology** (`model.graph: nx.Graph`) and the **directed interpersonal relationship layer** (`model.relationship_graph: nx.DiGraph`), computes structural degree centrality, measures block assortativity, and performs edge rewiring / community bridging. | `nx.Graph`, `nx.DiGraph`, `nx.watts_strogatz_graph`, `nx.barabasi_albert_graph`, `nx.erdos_renyi_graph`, `nx.stochastic_block_model`, `nx.spring_layout`, `nx.attribute_assortativity_coefficient` |
| **Mesa 3.5** (`mesa`) | Manages the **simulation lifecycle** (`mesa.Model`), **agent container and batch method dispatch** (`self.agents.do(...)`), **network spatial grid** wrapping the NetworkX graph (`mesa.discrete_space.Network` + `CellAgent`), **step-by-step data collection** (`mesa.DataCollector`), **parameter sweeps** (`mesa.batch_run`), and the **interactive web dashboard** (`SolaraViz`, `SpaceRenderer`). | `mesa.Model`, `mesa.discrete_space.CellAgent`, `mesa.discrete_space.Network`, `mesa.DataCollector`, `mesa.batch_run`, `mesa.visualization.SolaraViz` |

In short: **NetworkX** answers *"who is connected to whom, how strongly, and with how much directed trust?"*, while **Mesa** answers *"how do agents live on that graph, step forward together in time, record their states, and render in a browser?"*.

---

## 2. Module Dependency & Data Flow Map

```text
scripts/run_experiments.py  ──or──  experiments/{baseline,influence,sensitivity}_*.py
        │                                       │
        ▼                                       ▼
src/hidden_dissent/experiments.py  ──(multiprocessing pool)──►  HiddenDissentModel (model.py)
        │                                                             │
        │                                    ┌────────────────────────┼────────────────────────┐
        │                                    ▼                        ▼                        ▼
        │                             config.py                 network.py                 agent.py
        │                       (SimulationConfig,            (build_network,         (OpinionAgent,
        │                        scenario presets)           relationship_graph,       potentials &
        │                                                     copula attributes)       state updates)
        │                                                             │                        │
        │                                                             └───────────┬────────────┘
        │                                                                         ▼
        │                                                                    metrics.py
        │                                                            (compute_model_metrics,
        │                                                             norm_salience, BC, etc.)
        ▼
results/data/*.csv  ──────►  src/hidden_dissent/analysis.py  ──────►  results/figures/*.png
                                  (summarize_across_seeds,
                                   factorial OLS, 10 figures)

src/hidden_dissent/viz.py  ──►  imports model/agent/config/metrics (NEVER imports experiments.py)
```

Notice the strict architectural boundary: `model.py` never imports `viz.py` or `solara`, and `viz.py` never imports `experiments.py`. That guarantees batch experiments stay headless and fast, while the interactive UI runs on top of the exact same model physics.

---

## 3. File-by-File Module Walkthrough

### 3.1 `src/hidden_dissent/config.py` — Configuration & Scenario Presets
- **Purpose:** Defines valid parameter spaces, the immutable `SimulationConfig` dataclass, and the 12 named benchmark presets (`SCENARIO_NAMES`).
- **Key class:** `SimulationConfig` (`@dataclass(frozen=True)`). Using `frozen=True` prevents accidental mutation of shared configurations across parallel worker processes; variants are derived via `dataclasses.replace(cfg, ...)`.
- **`__post_init__()`:** Validates every numeric bound (e.g., `n_agents >= 1`, `0 < confidence_bound <= 1`, `norm_nonlinearity >= 1.0`, finite $\beta$ weights) immediately on creation so invalid runs fail fast with clear `ValueError` messages.
- **`to_model_kwargs()`:** Converts the dataclass to a dictionary and pops `steps`, because `steps` controls how long you run the model rather than how you construct `HiddenDissentModel`.
- **`get_scenario_config(name)`:**
  - *Input:* `name: str` in `SCENARIO_NAMES`.
  - *Returns:* A `SimulationConfig` configured for Family A (Emergence, where `init_expression_mean=None` enforces $e_i(0) = b_i(0)$), Family B (Persistence), or Family C (Transitions with `shock_step=30`).

```python
from dataclasses import replace
from hidden_dissent.config import get_scenario_config

base = get_scenario_config("emergence_skewed")
heterog = replace(base, influence_mode="heterogeneous", beta_experience_ep=1.5)
print(base.init_expression_mean, heterog.beta_experience_ep)  # None 1.5
```

### 3.2 `src/hidden_dissent/network.py` — Graph Topology, Attributes & Rewiring
- **Purpose:** Encapsulates all NetworkX graph construction, Gaussian-copula trait generation, directed relationship layers, and observable-only topology edits.
- **Key functions:**
  - `build_network(network_type, n_agents, avg_degree, rewire_prob, homophily, rng)` $\to$ `nx.Graph`: Builds an undirected simple graph (`erdos_renyi`, `watts_strogatz`, `barabasi_albert`, or `homophilic_sbm`), removes self-loops, and assigns balanced `block` node attributes (`0` for `node_id < N // 2`, `1` otherwise).
  - `assign_influence_weights(graph, mode, rng)` $\to$ `dict[int, float]`: Assigns baseline node weights `w_base` (`1.0` for `"uniform"` and `"heterogeneous"`, degree for `"degree"`, or lognormal draws for `"lognormal"`).
  - `compute_node_centralities(graph)` $\to$ `dict[int, float]`: Computes $\deg(i) / \max_k \deg(k) \in [0, 1]$.
  - `generate_agent_attributes(..., age_experience_corr, susceptibility_std, rng)` $\to$ `(age_percentiles, topic_experience_scores, susceptibilities)`: Uses a Gaussian copula (`_norm_cdf`) to draw synthetic normalised `age_percentile` $A_i \in (0, 1)$ and `topic_experience_score` $X_i \in (0, 1)$ with controlled correlation $\rho_{AX}$ and receiver susceptibility $\chi_i \in [0, 3]$. When `heterogeneous_attributes=False`, returns uniform $(0.5, 0.5, 1.0)$.
  - `build_relationship_graph(graph, block_by_node, ..., rng)` $\to$ `nx.DiGraph`: Creates directed edges `(u, v)` and `(v, u)` for every undirected edge `{u, v}`. Crucially, edge `(j, i)` stores `trust = T_{ij}` (receiver `i`'s trust in source `j`) and `relationship_strength = R_{ij}` (symmetric tie strength, optionally overridden for cross-block bridges via `weak_bridge_strength`).
  - `sync_relationship_graph(...)` and `add_community_bridges(...)`: Mutate or rebuild `relationship_graph` cleanly after mid-run rewiring or bridge insertion while preserving attributes on surviving edges.
  - `rewire_network_step(graph, public_expressions, rewire_fraction, homophily, rng)` $\to$ `nx.Graph`: Rewires edges using **only** `public_expressions` (preserving strict non-observability of private beliefs).
  - `network_segregation_assortativity(graph)` $\to$ `float`: Returns Newman's block assortativity coefficient $r_{\text{block}}$.

### 3.3 `src/hidden_dissent/agent.py` — `OpinionAgent` & Live Potential Math
- **Purpose:** Defines `OpinionAgent` (subclassing `mesa.discrete_space.CellAgent`) and pure mathematical helpers for age curves and directed influence potentials.
- **Key helper functions:**
  - `compute_age_effect(age_percentile, mode)` $\to$ `float`: Evaluates `zero`, `positive`, `negative`, or `inverted_u` ($4 A_j(1 - A_j)$).
  - `compute_directed_potentials(receiver, neighbor, relationship_graph, config, age_effect_mode=None)` $\to$ `(v_ep, v_norm)`: Reads live node attributes (`age_percentile`, `topic_experience_score`, `centrality`, `influence_weight`) and live edge `(neighbor.node_id, receiver.node_id)` attributes (`trust`, `relationship_strength`), returning unnormalised epistemic and normative potentials under `"exponential"` or `"additive"` aggregation. Computing live means mid-run shocks to `topic_experience_score` or `age_effect_mode` take effect immediately with zero stale caches.
- **Class `OpinionAgent`:**
  - **Stored state:** `node_id`, `private_belief`, `initial_belief` (immutable anchor), `public_expression`, `dissent_cost`, `influence_weight`, `stubbornness`, `block`, `age_percentile`, `topic_experience_score`, `centrality`, `susceptibility`, `received_signals` (`list[tuple[float, float]]`), plus staging buffers `_next_private_belief` and `_next_public_expression`.
  - **`_aggregate_signals()`** $\to$ `(r_bar, s_bar, w_info)`: Filters `received_signals` with $r > 0$, computes peak weight $\bar{r}_i = \max r$, weighted signal average $\bar{s}_i = \sum r s / \sum r$, and `w_info = info_weight * r_bar`.
  - **`compute_next_state()`:** Reads neighbors via `self.cell.neighborhood`, computes live potentials, builds the bounded-confidence attention set $\mathcal{A}_i(t)$ using only neighbors' `public_expression`, updates private belief via `convex_fj` or `weighted_logit_pooling` (using `_logit_delta` and `_expit`), computes normative weighted mean $\bar{e}_i^{\text{norm}}(t)$, applies `norm_salience`, and stages `_next_private_belief` and `_next_public_expression` without mutating `private_belief` or `public_expression`.
  - **`commit_next_state()`:** Copies `_next_private_belief` $\to$ `private_belief` and `_next_public_expression` $\to$ `public_expression`. This two-phase split guarantees synchronous updating—no agent sees a neighbor's step $t+1$ expression while computing step $t$.

### 3.4 `src/hidden_dissent/model.py` — `HiddenDissentModel` & Synchronous Loop
- **Purpose:** Orchestrates the entire ABM simulation: network creation, agent spawning, isolated RNG streams, BFS signal diffusion, two-phase agent updates, mid-run shocks, and `DataCollector` recording.
- **Key class:** `HiddenDissentModel(mesa.Model)`.
  - Supports both keyword construction (`HiddenDissentModel(scenario="combined", rng=42)`) and direct config construction (`HiddenDissentModel.from_config(cfg, rng=42)`).
  - **`_initialize(...)`:**
    1. Copies runtime-mutable fields (`_active_signal_rate`, `_active_info_accuracy`, `_active_base_credibility`, `_active_age_effect_mode`) from frozen `self.config`.
    2. Builds `self.graph`, draws `self._layout_seed`, and wraps the graph in `mesa.discrete_space.Network(self.graph, random=self.random, layout=None)` (`layout=None` skips expensive spring-layout work during batch runs; `model.layout_pos` computes it lazily only when requested by `viz.py`).
    3. Draws baseline `influence_weight`s and creates all `OpinionAgent` instances sorted by `node_id`, placing each onto `self.grid[node_id]`.
    4. Spawns an isolated child RNG `self._attr_rng` unconditionally so `"uniform"` and `"heterogeneous"` ($\beta = 0$) consume identical `self.rng` draws and match bit-for-bit.
    5. Populates $(A_i, X_i, C_i, \chi_i)$ and `self.relationship_graph`.
    6. Configures `mesa.DataCollector` with 16 model metrics (`MODEL_METRIC_NAMES`, including `belief_mae` and `belief_rmse`) and optional agent reporters (`collect_agent_data`). Immediately calls `self._collect_step_data()` (which computes `compute_model_metrics` once per step and passes it to `self.datacollector.collect(self)`) to record step $0$.
  - **`_diffuse_signals()`:** Clears `agent.received_signals` and `self.last_signal_transfers`, selects seeds via `_select_seed_nodes()` (`random`, `hubs`, or `fixed`), draws noisy signals around `true_state`, and runs **deterministic best-weight relaxation BFS** up to `signal_ttl` hops. Each directed edge draws its tie-modulated forwarding coin `p_edge` at most once per seed, and updates a receiver whenever a path delivers strictly higher `r_next`.
  - **`_apply_shock()`:** Fires when `step_count == shock_step` and mutates runtime state according to `shock_type` (`dissent_cost`, `network_rewire`, `info_access`, `community_bridge`, `credibility_shift`, or `influence_redistribution`). When topology changes, it refreshes `centrality`, rebuilds `self.grid`, and re-attaches `agent.cell`.

#### Trace of One Single Simulation Step (`model.step()`)
1. `self.step_count += 1`
2. `self._diffuse_signals()` $\to$ populates `agent.received_signals` and `model.last_signal_transfers` for step $t$.
3. `self.agents.do("compute_next_state")` $\to$ every `OpinionAgent` reads step-$t$ observables and stages `_next_private_belief` and `_next_public_expression`.
4. `self.agents.do("commit_next_state")` $\to$ every `OpinionAgent` commits step $t+1$ states simultaneously.
5. Optional `self._apply_shock()` if `step_count == shock_step`.
6. `self.datacollector.collect(self)` $\to$ calls `compute_model_metrics(self)` and appends one row to the model DataFrame (plus agent rows if `collect_agent_data=True`).

```python
from hidden_dissent.model import HiddenDissentModel

model = HiddenDissentModel(scenario="combined", rng=42)
for _ in range(10):
    model.step()

df = model.datacollector.get_model_vars_dataframe()
print(df[["mean_private_belief", "mean_public_expression", "hidden_dissent_fraction"]].tail(3))
```

### 3.5 `src/hidden_dissent/metrics.py` — Outcome Metrics & Diagnostics
- **Purpose:** Computes all 16 step-level population metrics and offline trajectory diagnostics.
- **Key functions:**
  - `slope_matched_logistic_kappa(gamma)` $\to$ `float`: Solves $(\kappa/4)/\tanh(\kappa/4) = \gamma$ so logistic norm salience matches the Hill midpoint derivative $g'(0.5) = \gamma$.
  - `norm_salience(m, gamma, mode="hill")` $\to$ `float`: Nonlinear S-curve $g_\gamma(m)$ supporting `"hill"` and slope-matched `"logistic"`.
  - `compute_hidden_dissent_at_threshold(beliefs, expressions, threshold=0.50)` $\to$ `float`: Fraction privately opposing the public majority relative to `threshold` while publicly complying.
  - `compute_model_metrics(model)` $\to$ `dict[str, float]`: Reads agent arrays (`private_belief`, `initial_belief`, `public_expression`, `block`, `received_signals`) and `model.last_signal_transfers` to return all 16 metrics in `MODEL_METRIC_NAMES`, including `belief_mae` and `belief_rmse` against `true_state`.
  - `bimodality_coefficient(values)`, `hysteresis_area(param_values, high_branch, low_branch)`, `cascade_jump_stats(series)`: Post-simulation diagnostics for distribution shape, loop area, and transition velocity.

### 3.6 `src/hidden_dissent/experiments.py` — Controlled Suites & Parallel Execution
- **Purpose:** Implements the experimental programme (Family A/B/C and Experiments 1–8), `run_single_experiment`, `run_mesa_batch`, and multiprocessing execution (`ProcessPoolExecutor`).
- **How a batch run works:**
  - Each experiment builder (e.g., `run_family_a_emergence`, `run_exp2_age_vs_expertise`, `run_exp7_factorial_interactions`) constructs a list of `(SimulationConfig, metadata_dict, keep_timeseries, extra_mode)` specifications and pairs each specification with `seeds = [100, 101, ...]`.
  - `_execute_task(task)` runs inside a worker process with `collect_agent_data=False`, steps `HiddenDissentModel.from_config` for `config.steps` steps, extracts final-step metrics plus optional diagnostics (`influence_stats`, `age_exp_groups`, `block_stats`, or `threshold_sensitivity`), and optionally attaches full trajectories (`keep_timeseries=True`).
  - `run_quick_suite(output_dir)` (5 seeds, lighter grids) and `run_full_suite(output_dir)` (100 matched seeds for core/factorial/robustness suites and 200 matched seeds for Exp 1) execute all 12 suites in a shared process pool and write 15 CSV files into `results/data/`.

### 3.7 `src/hidden_dissent/analysis.py` — Aggregation, Factorial OLS & Figures
- **Purpose:** Reads simulation CSV tables and computes statistical summaries and publication figures. Does **not** run simulations itself.
- **Key functions:**
  - `summarize_across_seeds(df, group_cols, metric_cols)` $\to$ `pd.DataFrame`: Computes `mean`, `std`, `median`, `iqr`, 5th/95th percentiles (`q05`, `q95`), and 95% $t$-confidence intervals (`ci95_low`, `ci95_high`) across random seeds.
  - `compare_matched_conditions(...)` $\to$ `pd.DataFrame`: Computes matched-seed paired mean differences, SD of differences, 95% $t$-CI, Cohen's $d_z$ and pooled Cohen's $d$, difference quantiles, and paired $t$-test $p$-values.
  - `compute_oat_sensitivity(df, param_col, target_col)` $\to$ `dict[str, float]`: Computes one-at-a-time normalized sensitivity.
  - `compute_factorial_effects(df, factor_cols, target_col)` $\to$ `pd.DataFrame`: Estimates $2^k$ main and interaction effects with 95% CIs and $p$-values via orthogonal $\{-1, +1\}$ contrast OLS.
  - `compute_hysteresis_summary(hyst_df)` $\to$ `pd.DataFrame`: Aggregates high vs. low branches across seeds and integrates `hysteresis_area`.
  - `generate_all_figures(results_dir, figures_dir)` $\to$ `list[Path]`: Reads the saved CSVs in `results/data/` and generates `fig1_family_a_emergence.png` through `fig10_exp8_robustness_thresholds.png` in `results/figures/`.

### 3.8 `src/hidden_dissent/viz.py` — Decoupled Solara Dashboard
- **Purpose:** Provides the interactive browser dashboard launched via `solara run src/hidden_dissent/viz.py`.
- **Key classes and components:**
  - `_SolaraHiddenDissentModel`: Thin subclass that clears Mesa 3.5's internal `self._scenario` attribute so `SolaraViz`'s Reset button works cleanly with string scenario presets.
  - `_RelationshipSpaceRenderer`: Subclasses Mesa's `SpaceRenderer` to draw nodes using `model.layout_pos` (lazy layout) and edges shaded/scaled by dyadic `relationship_strength` $R_{ij}$.
  - `observable_agent_portrayal(agent)`: Colors nodes strictly by observable `public_expression` and sizes them by mean incoming normative influence (`compute_agent_influence_profiles`).
  - `ObserverPrivateVsPublicPanel`: Plots $b_i(t)$ vs. $e_i(t)$ under an explicit red banner marking private beliefs as unobservable to agents.
  - `InfluenceAndRelationshipPanel`: Three-panel diagnostic showing (1) epistemic vs. normative agent profiles, (2) trait correlations explaining *why* agents are influential, and (3) directed trust $T_{ij}$ vs. relationship strength $R_{ij}$ across edges.
  - `LiveSignalTransfersPanel`: Plots live step-$t$ signal arrows, accuracy $a_{\text{info}}$, credibility $\kappa_0$, trust share $\omega_T$, and population exposure.
  - `create_solara_page(scenario="combined")`: Assembles `SolaraViz` with parameter sliders (`build_model_params`), the network renderer, custom Matplotlib panels, and Mesa time-series charts.

### 3.9 Entry Points: `scripts/run_experiments.py` and `experiments/*.py`
- **`scripts/run_experiments.py`:** Unified CLI accepting `--quick`, `--full`, `--output-dir`, `--figures-only`, and `--workers`. Calls `run_quick_suite` or `run_full_suite` to write `results/data/*.csv`, then calls `generate_all_figures` to write `results/figures/*.png`.
- **Modular wrappers in `experiments/`:**
  - `experiments/baseline_experiments.py`: Runs Family A, Family B, Family C, and Exp 1 (`--quick` or 100/200 matched seeds).
  - `experiments/influence_experiments.py`: Runs Exp 2, Exp 3, Exp 4, and Exp 7.
  - `experiments/sensitivity_analysis.py`: Runs Exp 8 (gamma sweep, hysteresis, robustness grid, threshold sensitivity).

---

## 4. End-to-End Data Pipeline: From Agents to CSVs and PNGs

1. **Agent level (`OpinionAgent`):** At each step $t$, `compute_next_state` + `commit_next_state` update `agent.private_belief` and `agent.public_expression`.
2. **Model level (`compute_model_metrics`):** Immediately after updating, `self._collect_step_data()` reads all $N$ agents into NumPy arrays and saves 16 scalar summary metrics (mean belief, mean expression, falsification gap, hidden dissent, bipolarity, `belief_mae`, `belief_rmse`, exposure, etc.) into an internal table.
3. **Experiment level (`_execute_task` & `_run_suite`):** At step $T$, `experiments.py` extracts the final row (plus optional Gini/group/threshold columns) or full trajectory DataFrame for each `(condition, seed)` pair and exports 15 tidy CSVs to `results/data/`.
4. **Analysis & plotting (`analysis.py`):** `generate_all_figures` reads those exact CSVs from disk—never re-running simulations—aggregates means and 95% $t$-CIs across seeds via `summarize_across_seeds`, and saves the 10 PNG figures in `results/figures/`. Consequently, you can regenerate or restyle every figure in seconds using `--figures-only`.
