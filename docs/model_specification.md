# Mathematical Model Specification: *Hidden Dissent, Visible Consensus*

This document specifies the exact mathematical formulation of the *Hidden Dissent, Visible Consensus* agent-based model and maps every variable, equation, boundary rule, and default parameter directly to the Python implementation in `src/hidden_dissent/` (`config.py`, `network.py`, `agent.py`, `model.py`, and `metrics.py`).

The design follows a deliberate minimality principle: build the smallest coherent dynamical system that strictly separates **unobservable private beliefs** from **observable public expressions**, while integrating Friedkin–Johnsen anchoring, bounded-confidence attention, multi-hop signal diffusion, and nonlinear Kuran-style reputational conformity.

---

## 1. State Variables and Parameter Dictionary

### 1.1 Agent-Level State Variables (`OpinionAgent` in `agent.py`)

Consider $N$ agents indexed by `node_id` $i \in \{0, \dots, N - 1\}$, placed one-to-one onto the nodes of an undirected simple graph $G = (V, E)$ with neighbor set $\mathcal{N}(i) = \{j \in V : \{i, j\} \in E\}$. At discrete step $t \in \{0, 1, \dots, T\}$:

| Symbol | Python Attribute | Domain | Meaning | Literature / Exploratory Status |
|---|---|---|---|---|
| $b_i(t)$ | `private_belief` | $[0, 1]$ | Private belief ($0=$ reject, $1=$ endorse); **strictly unobservable** to all $j \neq i$ | Literature (DeGroot 1974; Kuran 1995) |
| $b_i(0)$ | `initial_belief` | $[0, 1]$ | Immutable initial/inherent disposition anchoring agent $i$ | Literature (Friedkin & Johnsen 1990) |
| $e_i(t)$ | `public_expression` | $[0, 1]$ | Public expression observable to network neighbors $j \in \mathcal{N}(i)$ | Literature (Kuran 1995; continuous $[0,1]$ scale exploratory) |
| $c_i(t)$ | `dissent_cost` | $[0, \infty)$ | Reputational cost weight on deviating from neighborhood norm at step $t$ | Literature (Kuran 1989, 1995) |
| $w_i$ | `influence_weight` | $(0, \infty)$ | Positive social visibility / persuasion weight | Literature (DeGroot 1974; Barabási & Albert 1999) |
| $\lambda_{\text{anchor}}$ | `stubbornness` | $[0, 1]$ | Weight placed on initial disposition $b_i(0)$ | Literature (Friedkin & Johnsen 1990) |
| $\text{block}_i$ | `block` | $\{0, 1\}$ | Structural group label ($0$ for $i < \lfloor N/2 \rfloor$, $1$ otherwise) | Exploratory balanced two-group partition |
| $\mathcal{S}_i(t)$ | `received_signals` | list of $(s, q_{\text{eff}})$ | External/diffused signal packets delivered to $i$ during step $t$ | Exploratory network signal packet buffer |

### 1.2 Model-Level Runtime State (`HiddenDissentModel` in `model.py`)

| Python Attribute | Type | Meaning |
|---|---|---|
| `config` | `SimulationConfig` | Resolved immutable configuration governing the run |
| `scenario_name` | `str` | Preset label (`SCENARIO_NAMES` or `"custom"`) |
| `step_count` | `int` | Current completed step index $t$ ($0$ after initialization) |
| `graph` | `nx.Graph` | Current undirected simple interaction graph (no self-loops) |
| `grid` / `space` | `mesa.discrete_space.Network` | Mesa 3.5 discrete network space with fixed spring-layout coordinates |
| `last_signal_transfers` | `list[tuple[int, int, float, float]]` | List of `(u, v, signal_val, q_next)` edges traversed in step $t$ |
| `datacollector` | `mesa.DataCollector` | Collects model-level metrics and agent states at $t = 0$ and after each step |

### 1.3 Configuration Parameters (`SimulationConfig` in `config.py`)

All parameters are validated in `SimulationConfig.__post_init__`:

| Symbol | Python Field | Valid Domain | Default | Category | Literature / Exploratory Status |
|---|---|---|---|---|---|
| $N$ | `n_agents` | $\mathbb{Z}_{\ge 1}$ | `80` | Population | Standard simulation scale |
| $T$ | `steps` | $\mathbb{Z}_{\ge 1}$ | `80` | Horizon | Excluded from `to_model_kwargs()` |
| — | `network_type` | `{"erdos_renyi", "watts_strogatz", "barabasi_albert", "homophilic_sbm"}` | `"watts_strogatz"` | Topology | Literature (WS 1998; BA 1999; SBM exploratory) |
| $k$ | `avg_degree` | $\mathbb{Z}_{\ge 0}$ | `6` | Topology | Standard sparse graph density |
| $p_{\text{ws}}$ | `rewire_prob` | $[0, 1]$ | `0.15` | Topology | Literature (Watts & Strogatz 1998) |
| $h$ | `homophily` | $[0, 1]$ | `0.5` | Topology | Literature concept (McPherson et al. 2001); SBM mapping exploratory |
| — | `influence_mode` | `{"uniform", "degree", "lognormal"}` | `"uniform"` | Visibility | Literature-motivated heterogeneity |
| — | `belief_update_mode` | `{"convex_fj", "bayesian_log_odds"}` | `"convex_fj"` | Belief rule | Literature baselines (FJ 1990; Acemoglu et al. 2011) |
| $\lambda_{\text{anchor}}$ | `stubbornness` | $[0, 1]$ | `0.25` | Belief rule | Literature (Friedkin & Johnsen 1990) |
| $\lambda_{\text{soc}}$ | `social_influence` | $[0, \infty)$ | `0.35` | Belief rule | Literature (DeGroot 1974; FJ 1990) |
| $\lambda_{\text{info}}$ | `info_weight` | $[0, \infty)$ | `0.60` | Evidence | Literature-motivated evidence responsiveness |
| $\varepsilon$ | `confidence_bound` | $(0, 1]$ | `0.35` | Attention | Literature (Hegselmann & Krause 2002) |
| $c$ | `dissent_cost` | $[0, \infty)$ | `2.5` | Conformity | Literature (Kuran 1989, 1995) |
| $\sigma_c$ | `dissent_cost_std` | $[0, \infty)$ | `0.0` | Conformity | Exploratory threshold/cost heterogeneity (Granovetter 1978) |
| $\gamma$ | `norm_nonlinearity` | $[1.0, \infty)$ | `4.0` | Conformity | Exploratory smooth synthesis of Kuran/Granovetter thresholds |
| $\eta$ | `signal_rate` | $[0, 1]$ | `0.20` | Diffusion | Exploratory injection rate |
| $q$ | `signal_quality` | $[0, 1]$ | `0.85` | Diffusion | Literature (noisy signal precision; BHW 1992) |
| $v_{\text{true}}$ | `true_state` | $[0, 1]$ | `0.15` | Diffusion | Literature (ground-truth state; Banerjee 1992) |
| $\sigma_{\text{sig}}$ | `signal_noise_scale` | $[0, \infty)$ | `0.35` | Diffusion | Exploratory signal noise scaling |
| $\sigma_{\text{belief}}$ | `belief_noise_std` | $[0, \infty)$ | `0.0` | Belief rule | Exploratory cognitive/update noise |
| $p_{\text{tx}}$ | `p_tx` | $[0, 1]$ | `0.70` | Diffusion | Exploratory forwarding probability |
| $\delta_{\text{hop}}$ | `delta_hop` | $[0, 1]$ | `0.85` | Diffusion | Exploratory multi-hop credibility decay |
| $L_{\text{ttl}}$ | `signal_ttl` | $\mathbb{Z}_{\ge 0}$ | `3` | Diffusion | Exploratory hop horizon |
| — | `signal_seed_mode` | `{"random", "hubs", "fixed"}` | `"random"` | Diffusion | Exploratory targeting modes |
| $\mu_{b,0}$ | `init_belief_mean` | $[0, 1]$ | `0.32` | Init | Exploratory initial disposition mean |
| $\sigma_{b,0}$ | `init_belief_std` | $[0, \infty)$ | `0.12` | Init | Exploratory initial disposition dispersion |
| $\mu_{e,0}$ | `init_expression_mean` | $[0, 1] \cup \{\text{None}\}$ | `0.85` | Init | Exploratory initial public norm (`None` sets $e_i(0)=b_i(0)$) |
| $\sigma_{e,0}$ | `init_expression_std` | $[0, \infty)$ | `0.05` | Init | Exploratory initial expression dispersion |
| $T_{\text{shock}}$ | `shock_step` | $\mathbb{Z}_{\ge 1} \cup \{\text{None}\}$ | `None` | Shock | Exploratory institutional/structural shock timing |
| — | `shock_type` | `{"dissent_cost", "network_rewire"}` | `"dissent_cost"` | Shock | Exploratory (Kuran 1991 vs. homophilic sorting) |
| $\alpha_c$ | `shock_cost_multiplier` | $[0, \infty)$ | `0.25` | Shock | Exploratory cost multiplier |
| $f_{\text{rewire}}$ | `shock_rewire_fraction` | $[0, 1]$ | `0.30` | Shock | Exploratory fraction of edges rewired |
| $h_{\text{shock}}$ | `shock_homophily` | $[0, 1]$ | `0.80` | Shock | Exploratory expression-homophilic rewiring probability |

**Configuration Precedence Rule (`HiddenDissentModel.__init__`):** When `scenario` is provided and not `"custom"`, initialization begins from `get_scenario_config(scenario)`; otherwise it begins from `SimulationConfig()`. Any explicitly passed keyword argument (including explicit `None` for nullable fields such as `init_expression_mean` and `shock_step`) overrides the corresponding field on that base configuration. `HiddenDissentModel.from_config(config, rng=...)` bypasses scenario lookup and uses `config` directly.

---

## 2. Observability Invariant, Initialization, and Synchronous Execution

### 2.1 Strict Non-Observability Invariant

No agent $i$'s update of $b_i(t+1)$ or $e_i(t+1)$—and no network rewiring operation—may read $b_j(t)$ for any $j \neq i$, nor any global aggregate $\bar{b}(t)$. Every agent $i$ accesses **strictly**:
1. Its own internal history and parameters: $b_i(0)$, $b_i(t)$, $c_i(t)$, and $\lambda_{\text{anchor}}$;
2. Its network neighbors' observable public states and weights: $\{(e_j(t), w_j) : j \in \mathcal{N}(i)\}$;
3. Signal packets $\mathcal{S}_i(t)$ delivered to node $i$ during step $t$.

### 2.2 Initialization ($t = 0$)

After constructing the graph $G$, spring layout coordinates (`nx.spring_layout`), Mesa `Network` space, and influence weights $\{w_i\}$, agents are initialized in ascending `node_id` order ($i = 0, \dots, N - 1$):

$$b_i(0) = \begin{cases} \operatorname{clip}\!\big(\mathcal{N}(\mu_{b,0}, \sigma_{b,0}^2),\; 0,\; 1\big) & \text{if } \sigma_{b,0} > 0, \\ \operatorname{clip}(\mu_{b,0},\; 0,\; 1) & \text{if } \sigma_{b,0} = 0, \end{cases}$$

$$e_i(0) = \begin{cases} b_i(0) & \text{if } \mu_{e,0} = \text{None}, \\ \operatorname{clip}\!\big(\mathcal{N}(\mu_{e,0}, \sigma_{e,0}^2),\; 0,\; 1\big) & \text{if } \mu_{e,0} \neq \text{None} \text{ and } \sigma_{e,0} > 0, \\ \operatorname{clip}(\mu_{e,0},\; 0,\; 1) & \text{if } \mu_{e,0} \neq \text{None} \text{ and } \sigma_{e,0} = 0, \end{cases}$$

$$c_i(0) = \begin{cases} \max\!\big(0,\; c + \mathcal{N}(0, \sigma_c^2)\big) & \text{if } \sigma_c > 0, \\ c & \text{if } \sigma_c = 0. \end{cases}$$

The data collector records step $t = 0$ immediately at the end of initialization.

### 2.3 Five-Phase Synchronous Step Schedule (`HiddenDissentModel.step`)

To eliminate activation-order artifacts and keep steady-state fixed points analytically clean, each call to `step()` increments `self.step_count` by $1$ and executes five sequential phases:

1. **Signal Diffusion Phase (`_diffuse_signals`):** Clears prior `received_signals` and `last_signal_transfers`, injects new packets around `true_state`, and propagates them via within-step breadth-first search (BFS).
2. **Stage Compute Phase (`self.agents.do("compute_next_state")`):** Every agent computes `_next_private_belief` and `_next_public_expression` reading only step-$t$ states and step-$t$ signals.
3. **Commit Phase (`self.agents.do("commit_next_state")`):** Every agent synchronously commits `private_belief = _next_private_belief` and `public_expression = _next_public_expression`.
4. **Shock Phase (`_apply_shock`):** Executed if and only if `shock_step is not None` and `step_count == shock_step`. Applies either the `dissent_cost` multiplier or `network_rewire`.
5. **Data Collection Phase (`self.datacollector.collect(self)`):** Records all 9 model metrics and agent variables at the completed step.

---

## 3. Signal Generation and Within-Step BFS Diffusion

At the start of step $t$ (`_diffuse_signals` in `model.py`):

1. **No-Information Guard:** Clear `agent.received_signals` for all agents and reset `last_signal_transfers = []`. If $\eta = 0$ (`signal_rate == 0.0`) or $\lambda_{\text{info}} = 0$ (`info_weight == 0.0`), terminate immediately without drawing random numbers or injecting signals.
2. **Seed Selection (`_select_seed_nodes`):** Over sorted node IDs $V = \{0, \dots, N-1\}$:
   - `"random"`: each node $u \in V$ is independently seeded with probability $\eta$.
   - `"hubs"`: select the top $\max(1, \operatorname{round}(\eta N))$ nodes ranked by $(-\deg(u), u)$ (highest degree first, ascending `node_id` tie-break).
   - `"fixed"`: select `[0]` with probability $\eta$ (deterministically if $\eta \ge 1.0$).
3. **Packet Injection:** Each selected seed node $u$ generates one initial packet $(s_u, q)$ where:
   $$\sigma_{\text{noise}} = \sigma_{\text{sig}} (1 - q), \qquad \xi_u \sim \begin{cases} \mathcal{N}(0, \sigma_{\text{noise}}^2) & \text{if } \sigma_{\text{noise}} > 0, \\ 0 & \text{if } \sigma_{\text{noise}} = 0, \end{cases}$$
   $$s_u = \operatorname{clip}\!\big(v_{\text{true}} + \xi_u,\; 0,\; 1\big).$$
   Thus the noise **standard deviation** is $\sigma_{\text{sig}}(1 - q)$ (when $q = 1$, signals equal $v_{\text{true}}$ with zero noise). The packet $(s_u, q)$ is appended directly to seed agent $u$'s `received_signals`.
4. **Within-Step BFS Propagation:** If $L_{\text{ttl}} > 0$ and $q > 0$, initialize a per-packet `visited` set $\{u\}$ and queue `[(u, 0, q)]`. While the queue is non-empty, pop `(curr, hop, q_eff)`. If `hop >= L_ttl` or `q_eff <= 0`, stop expanding `curr`. Otherwise, iterate over neighbors `nbr` of `curr` in ascending sorted `node_id` order. For each `nbr` not in `visited`, forward with probability $p_{\text{tx}} \cdot q_{\text{eff}}$:
   - Add `nbr` to `visited` (preventing back-loops along undirected cycles).
   - Attenuate quality: $q_{\text{next}} = q_{\text{eff}} \cdot \delta_{\text{hop}}$.
   - Append `(s_u, q_next)` to `nbr`'s `received_signals` and `(curr, nbr, s_u, q_next)` to `model.last_signal_transfers`.
   - Enqueue `(nbr, hop + 1, q_next)`.
5. **Agent Signal Aggregation (`OpinionAgent._aggregate_signals`):** Filter $\mathcal{S}_i(t)$ to positive-quality packets $\mathcal{S}_i^+(t) = \{(s, q_{\text{eff}}) \in \mathcal{S}_i(t) : q_{\text{eff}} > 0\}$. Let $Q_i(t) = \sum_{(s, q_{\text{eff}}) \in \mathcal{S}_i^+(t)} q_{\text{eff}}$. If $\mathcal{S}_i^+(t) = \emptyset$ or $Q_i(t) \le 0$, set $\bar{q}_i(t) = 0$, $\bar{s}_i(t) = 0$, and $w_{\text{info},i}(t) = 0$. Otherwise:
   $$\bar{q}_i(t) = \max_{(s, q_{\text{eff}}) \in \mathcal{S}_i^+(t)} q_{\text{eff}}, \qquad \bar{s}_i(t) = \frac{1}{Q_i(t)}\sum_{(s, q_{\text{eff}}) \in \mathcal{S}_i^+(t)} q_{\text{eff}}\, s, \qquad w_{\text{info},i}(t) = \lambda_{\text{info}}\,\bar{q}_i(t).$$

---

## 4. Private Belief Update: Canonical Baseline and Alternative Comparison

### 4.1 Bounded-Confidence Social Attention

Agent $i$ constructs its bounded-confidence attention set over neighbors' **observable public expressions** $e_j(t)$ relative to its own private belief $b_i(t)$:

$$\mathcal{A}_i(t) = \big\{ j \in \mathcal{N}(i) : |e_j(t) - b_i(t)| \le \varepsilon \big\}.$$

If $\mathcal{A}_i(t) \neq \emptyset$ and $\sum_{j \in \mathcal{A}_i(t)} w_j > 0$, the attention-weighted public expression mean and social weight are:

$$\bar{e}_i^{\text{att}}(t) = \frac{\sum_{j \in \mathcal{A}_i(t)} w_j\, e_j(t)}{\sum_{j \in \mathcal{A}_i(t)} w_j}, \qquad w_{\text{soc},i}(t) = \lambda_{\text{soc}}.$$

If $\mathcal{A}_i(t) = \emptyset$ (or its weight sum is non-positive), then $w_{\text{soc},i}(t) = 0$ and $\bar{e}_i^{\text{att}}(t) = 0$. Note that when $\varepsilon = 1.0$, $|e_j(t) - b_i(t)| \le 1$ holds for every $e_j, b_i \in [0, 1]$, recovering unfiltered neighbor attention $\mathcal{A}_i(t) = \mathcal{N}(i)$.

### 4.2 Normalized Anchoring and Self-Inertia Weights

Define the four non-negative belief weights:

$$w_{\text{anchor}} = \lambda_{\text{anchor}}, \qquad w_{\text{self}} = 1 - \lambda_{\text{anchor}}, \qquad w_{\text{soc},i}(t) = \lambda_{\text{soc}}\,\mathbb{I}\!\left[\sum_{j \in \mathcal{A}_i(t)} w_j > 0\right], \qquad w_{\text{info},i}(t) = \lambda_{\text{info}}\,\bar{q}_i(t).$$

Because $w_{\text{anchor}} + w_{\text{self}} = 1$ identically for every $\lambda_{\text{anchor}} \in [0, 1]$, the total denominator

$$W_i(t) = w_{\text{anchor}} + w_{\text{self}} + w_{\text{soc},i}(t) + w_{\text{info},i}(t) \ge 1 > 0$$

never vanishes, and $\lambda_{\text{anchor}} = 1$ preserves the exact pure-anchoring limit where $w_{\text{self}} = 0$ while $b_i(0)$ retains unit base weight.

### 4.3 Canonical Update (`belief_update_mode = "convex_fj"`)

The deterministic target is the convex combination:

$$b_i^{\text{det}}(t+1) = \frac{w_{\text{anchor}}\,b_i(0) + w_{\text{self}}\,b_i(t) + w_{\text{soc},i}(t)\,\bar{e}_i^{\text{att}}(t) + w_{\text{info},i}(t)\,\bar{s}_i(t)}{W_i(t)}.$$

With optional cognitive noise $\nu_{i,t} \sim \mathcal{N}(0, \sigma_{\text{belief}}^2)$ (zero when `belief_noise_std == 0.0`):

$$b_i(t+1) = \operatorname{clip}\!\big(b_i^{\text{det}}(t+1) + \nu_{i,t},\; 0,\; 1\big).$$

When $\sigma_{\text{belief}} = 0$, convexity guarantees $b_i(t+1) \in [0, 1]$ identically without boundary distortion.

### 4.4 Alternative Baseline (`belief_update_mode = "bayesian_log_odds"`)

To compare linear opinion pooling against multiplicative evidence accumulation in log-odds space (analogous to bounded-belief Bayesian network updating), define the $\delta$-clipped log-odds transform with $\delta = 10^{-4}$ (`_LOGIT_DELTA = 1e-4`) and logistic inverse (`_expit`):

$$\operatorname{clip}_\delta(p) = \min\!\big(1 - \delta,\; \max(\delta, p)\big), \qquad \operatorname{logit}_\delta(p) = \ln\!\left(\frac{\operatorname{clip}_\delta(p)}{1 - \operatorname{clip}_\delta(p)}\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}.$$

Crucially, zero-weight terms are **short-circuited** before evaluating $\operatorname{logit}_\delta$ so that missing signals ($\bar{s}_i = 0$ when $w_{\text{info},i} = 0$), empty attention sets ($\bar{e}_i^{\text{att}} = 0$ when $w_{\text{soc},i} = 0$), or pure-anchoring/pure-self boundaries ($\lambda_{\text{anchor}} \in \{0, 1\}$) never inject artificial $\operatorname{logit}_\delta(0)$ terms:

$$z_i(t) = \frac{w_{\text{anchor}}\mathbb{I}_{w_{\text{anchor}}>0}\operatorname{logit}_\delta(b_i(0)) + w_{\text{self}}\mathbb{I}_{w_{\text{self}}>0}\operatorname{logit}_\delta(b_i(t)) + w_{\text{soc},i}(t)\mathbb{I}_{w_{\text{soc},i}(t)>0}\operatorname{logit}_\delta(\bar{e}_i^{\text{att}}(t)) + w_{\text{info},i}(t)\mathbb{I}_{w_{\text{info},i}(t)>0}\operatorname{logit}_\delta(\bar{s}_i(t))}{W_i(t)},$$

$$b_i^{\text{det}}(t+1) = \sigma(z_i(t)), \qquad b_i(t+1) = \operatorname{clip}\!\big(b_i^{\text{det}}(t+1) + \nu_{i,t},\; 0,\; 1\big).$$

### 4.5 Analytical Comparison and Default Selection

| Property | `convex_fj` (Canonical Default) | `bayesian_log_odds` (Alternative Baseline) |
|---|---|---|
| **Aggregation Geometry** | Arithmetic weighted mean in $[0, 1]$ | Geometric mean of odds (linear in log-odds $\mathbb{R}$) |
| **Behavior near $0$ or $1$** | Linear sensitivity across entire $[0, 1]$ interval | Extreme beliefs near $0$ or $1$ carry large $\lvert \operatorname{logit}_\delta \rvert$, resisting moderate counter-evidence unless $\delta$ clips them |
| **Special-Case Exactness** | Recovers exact DeGroot (1974), Friedkin–Johnsen (1990), and Hegselmann–Krause (2002) limits | Diverges from classical linear DeGroot/FJ fixed points; depends on arbitrary regularization floor $\delta$ |
| **Rationale for Default** | Cleanly reproduces established linear/BC benchmarks without boundary artifacts | Retained as an explicit ablation mode to test whether qualitative tipping results hold under multiplicative odds pooling |

---

## 5. Public Expression Update and Nonlinear Conformity Regimes

### 5.1 Isolated-Node Rule and Full-Neighborhood Norm

Unlike private selective attention $\mathcal{A}_i(t)$, reputational pressure comes from **all** visible neighbors $\mathcal{N}(i)$, regardless of whether their expressed views lie within $\varepsilon$:

- If $\mathcal{N}(i) = \emptyset$ or $\sum_{j \in \mathcal{N}(i)} w_j \le 0$, agent $i$ faces no local social sanction and expresses its private belief directly:
  $$e_i(t+1) = b_i(t+1).$$
- Otherwise, compute the influence-weighted neighborhood expression norm:
  $$\bar{e}_i^{\text{norm}}(t) = \frac{\sum_{j \in \mathcal{N}(i)} w_j\, e_j(t)}{\sum_{j \in \mathcal{N}(i)} w_j}.$$

### 5.2 Norm-Salience Map and Best-Response Utility

For $\gamma \ge 1$ (`norm_nonlinearity`), define the symmetric Hill-type norm-salience function $g_\gamma : [0, 1] \to [0, 1]$ (`norm_salience` in `metrics.py`):

$$g_\gamma(m) = \begin{cases} 0 & \text{if } m \le 0, \\ m & \text{if } 0 < m < 1 \text{ and } \gamma = 1, \\ \dfrac{m^\gamma}{m^\gamma + (1 - m)^\gamma} & \text{if } 0 < m < 1 \text{ and } \gamma > 1, \\ 1 & \text{if } m \ge 1. \end{cases}$$

(In floating-point arithmetic, if extreme $\gamma$ causes $m^\gamma + (1 - m)^\gamma \le 0$, the code falls back cleanly to $1.0$ for $m \ge 0.5$ and $0.0$ otherwise.) Note that $g_\gamma(0.5) = 0.5$ for all $\gamma \ge 1$, and as $\gamma$ increases above $1$, $g_\gamma(m)$ steepens into an S-shaped threshold curve amplifying whichever side of $0.5$ holds the neighborhood majority.

At step $t$, after staging $b_i(t+1)$, agent $i$ chooses $e \in [0, 1]$ to maximize a quadratic compromise utility balancing expressive integrity against reputational conformity:

$$U_i(e) = -\frac{1}{2}\big(e - b_i(t+1)\big)^2 - \frac{c_i(t)}{2}\Big(e - g_\gamma\!\big(\bar{e}_i^{\text{norm}}(t)\big)\Big)^2.$$

Setting $\frac{\partial U_i}{\partial e} = 0$ yields the unique global maximizer (which automatically lies in $[0, 1]$ whenever $b_i(t+1), g_\gamma(\bar{e}_i^{\text{norm}}(t)) \in [0, 1]$ and $c_i(t) \ge 0$, clipped to $[0, 1]$ for numerical safety):

$$e_i(t+1) = \operatorname{clip}\!\left(\frac{b_i(t+1) + c_i(t)\, g_\gamma\!\big(\bar{e}_i^{\text{norm}}(t)\big)}{1 + c_i(t)},\; 0,\; 1\right).$$

### 5.3 Analytical Limits and Bistability

Three analytical regimes clarify how the public expression rule behaves:

1. **Zero Dissent Cost ($c_i(t) = 0$):** The conformity term vanishes and $e_i(t+1) = b_i(t+1)$ identically at every step, reducing the falsification gap $|e_i - b_i|$ to zero.
2. **Linear Conformity Limit ($\gamma = 1$):** Because $g_1(m) = m$, the update becomes $e_i(t+1) = \frac{b_i(t+1) + c_i(t)\bar{e}_i^{\text{norm}}(t)}{1 + c_i(t)}$. In a homogeneous connected graph with constant private beliefs $b_i(t) \equiv b$, any steady state satisfies $(1 + c)e^* = b + c e^*$, giving the **unique** fixed point $e^* = b$. Thus $\gamma = 1$ cannot sustain steady-state pluralistic ignorance, hysteresis, or saddle-node tipping once initial conditions relax.
3. **Nonlinear Bistability and Cascades ($\gamma > 1$):** In a mean-field homogeneous population with constant belief $b$ and cost $c$, steady states solve:
   $$e^* = \frac{b + c\, g_\gamma(e^*)}{1 + c}.$$
   For $\gamma = 4.0$, $c = 3.0$, and moderate private dissent $b = 0.30$, the curve $\frac{b + c\, g_\gamma(e)}{1 + c}$ intersects the $45^\circ$ line at three fixed points: two stable equilibria ($e^*_{\text{low}} \approx 0.075$ and $e^*_{\text{high}} \approx 0.82$) separated by an unstable threshold ($e^*_{\text{mid}} \approx 0.53$). Starting near $e(0) = 0.85$, the population remains trapped in visible endorsement ($e^*_{\text{high}}$) despite private rejection ($b = 0.30 < 0.5$)—genuine pluralistic ignorance—until a reduction in $c$ or an influx of counter-evidence pushes $\bar{e}^{\text{norm}}$ past the saddle-node boundary, triggering a rapid cascade to $e^*_{\text{low}}$.

---

## 6. Network Topologies, Influence Weights, and Shock Mechanisms

### 6.1 Network Constructors (`network.py`)

For $N = 1$ or $k = 0$, `build_network` returns an empty graph on $N$ nodes. Otherwise, all graphs are simple undirected graphs over $\{0, \dots, N-1\}$ with self-loops removed and balanced block labels $\text{block}_i = \mathbb{I}[i \ge \lfloor N/2 \rfloor]$:

1. **`erdos_renyi`:** Independent edge probability $p = \min\!\big(1.0,\; k / \max(1, N - 1)\big)$.
2. **`watts_strogatz`:** Complete graph $K_2$ if $N = 2$; otherwise ring lattice degree $k_{\text{ws}} = \min(k, N - 1)$ adjusted to an even integer (if odd, $k_{\text{ws}} - 1$ when $k_{\text{ws}} > 1$, else $\min(2, N - 1)$) with rewiring probability `rewire_prob`.
3. **`barabasi_albert`:** Preferential attachment with $m = \min\!\big(\max(1, \operatorname{round}(k / 2)),\; N - 1\big)$ edges per new node.
4. **`homophilic_sbm`:** Two-block stochastic block model with block sizes $n_0 = \lfloor N/2 \rfloor$ and $n_1 = N - n_0$. Setting $p_{\text{avg}} = \min\!\big(1.0,\; k / \max(1, N - 1)\big)$, intra-block and inter-block connection probabilities are:
   $$p_{\text{out}} = p_{\text{avg}}(1 - h), \qquad p_{\text{in}} = \min\!\big(1.0,\; p_{\text{avg}}(1 + h)\big).$$
   At $h = 0$, $p_{\text{in}} = p_{\text{out}} = p_{\text{avg}}$ (the Erdős–Rényi limit); as $h \to 1$, inter-block ties vanish while intra-block density doubles, keeping expected mean degree near $k$ (for $p_{\text{avg}}(1 + h) \le 1$).

### 6.2 Influence Weights (`assign_influence_weights`)

- **`"uniform"`:** $w_i = 1.0$ for all $i$.
- **`"degree"`:** $w_i = \max\!\big(1.0,\; \deg(i)\big)$.
- **`"lognormal"`:** $w_i = \max\!\big(10^{-3},\; \tilde{w}_i\big)$ with $\tilde{w}_i \stackrel{\text{i.i.d.}}{\sim} \operatorname{LogNormal}(\mu = 0,\; \sigma = 0.75)$.

### 6.3 Institutional and Structural Shocks (`_apply_shock`)

When `step_count == shock_step`:
- **`shock_type = "dissent_cost"`:** Updates every agent's dissent cost via $c_i \leftarrow \max(0.0,\; c_i \cdot \alpha_c)$, where $\alpha_c =$ `shock_cost_multiplier` (e.g., $0.25$ for liberalization or anonymity protection).
- **`shock_type = "network_rewire"`:** Calls `rewire_network_step` using **only** `public_expressions` (preserving strict belief non-observability). Specifically, $\min(\operatorname{round}(f_{\text{rewire}} |E|),\; |E|)$ distinct edges are sampled without replacement (no-op if $0$ edges selected or $N < 3$). For each sampled edge $\{u, v\}$ still present:
  - Choose `anchor` uniformly from $\{u, v\}$ (swapping to the other endpoint if `anchor` already connects to every other node; skip if neither has available non-neighbors).
  - With probability $h_{\text{shock}}$ (`shock_homophily`), connect `anchor` to a non-neighbor $w$ minimizing $|e_{\text{anchor}}(t) - e_w(t)|$ (breaking ties within $10^{-12}$ uniformly at random); with probability $1 - h_{\text{shock}}$, connect `anchor` to a uniformly sampled non-neighbor.
  - Remove $\{u, v\}$ and add `{anchor, target}`, then rebuild `model.grid` / `model.space` over the fixed node set while preserving every agent's state and layout position.

---

## 7. Evaluation Metrics, Nonlinearity Diagnostics, and Benchmark Scenarios

### 7.1 Step-Level Model Metrics (`MODEL_METRIC_NAMES` in `metrics.py`)

All population variances and standard deviations use population normalization (`ddof=0`). Let $\operatorname{sgn}_0(x) = +1$ if $x \ge 0$ else $-1$:

1. **`mean_private_belief`:** $\bar{b}(t) = \frac{1}{N}\sum_{i=1}^N b_i(t)$.
2. **`mean_public_expression`:** $\bar{e}(t) = \frac{1}{N}\sum_{i=1}^N e_i(t)$.
3. **`mean_falsification_gap`:** $G(t) = \frac{1}{N}\sum_{i=1}^N |e_i(t) - b_i(t)|$.
4. **`signed_falsification_bias`:** $B(t) = \bar{e}(t) - \bar{b}(t)$.
5. **`private_polarization`:** $\operatorname{Std}_{ddof=0}\!\big(b(t)\big)$.
6. **`public_polarization`:** $\operatorname{Std}_{ddof=0}\!\big(e(t)\big)$.
7. **`consensus_index`:** $\max\!\big(0.0,\; 1.0 - 4.0\,\operatorname{Var}_{ddof=0}(e(t))\big) \in [0, 1]$ ($1.0$ at unanimity or empty agent list; $0.0$ at a $50/50$ split on $\{0, 1\}$).
8. **`hidden_dissent_fraction`:** Fraction of agents privately on the opposite side of $0.5$ from the public majority while publicly complying with that majority:
   $$H(t) = \frac{1}{N}\sum_{i=1}^N \mathbb{I}\!\Big[\operatorname{sgn}_0\big(b_i(t) - 0.5\big) \neq \operatorname{sgn}_0\big(\bar{e}(t) - 0.5\big) \;\wedge\; \operatorname{sgn}_0\big(e_i(t) - 0.5\big) = \operatorname{sgn}_0\big(\bar{e}(t) - 0.5\big)\Big].$$
9. **`signal_transfer_count`:** Number of hop-level packet transmissions `len(model.last_signal_transfers)` during step $t$.

### 7.2 Nonlinearity and Tipping Diagnostics (`metrics.py` & `analysis.py`)

To distinguish genuine nonlinear bistability and threshold cascades from smooth monotonic transitions:

1. **Sarle's Bimodality Coefficient (`bimodality_coefficient`):** Across final $\bar{e}(T)$ values from $n$ independent seeds, compute Pearson moments ($m_2 = \operatorname{Var}_{ddof=0}$, $g_1 = m_3 / m_2^{3/2}$, $g_2 = m_4 / m_2^2 - 3$). Return `0.0` if $n < 4$, $m_2 \le 10^{-12}$, or $g_2 + 3 \le 0$; otherwise:
   $$BC = \frac{g_1^2 + 1}{g_2 + 3}.$$
   Values exceeding $5/9 \approx 0.556$ indicate multimodal/bimodal separation near critical thresholds.
2. **Hysteresis Loop Area (`hysteresis_area`):** Compare final $\bar{e}(T)$ across $c \in [0, 4.0]$ between high-initial-expression runs (`init_expression_mean = 0.90`) and low-initial-expression runs (`init_expression_mean = 0.10`), holding `init_belief_mean = 0.32`. Sort parameter points $c_{(1)} \le \dots \le c_{(K)}$ and integrate $|\bar{e}_{\text{high}}(c) - \bar{e}_{\text{low}}(c)|$ via the trapezoidal rule (`0.0` if $K < 2$).
3. **Susceptibility ($\chi$) and Cascade Jump Statistics (`cascade_jump_stats`):**
   - Seed susceptibility: $\chi = N \cdot \operatorname{Var}_{ddof=0,\text{seeds}}\!\big(\bar{e}(T)\big)$, which peaks sharply near phase boundaries.
   - Trajectory jump metrics: $\text{max\_cascade\_velocity} = \max_{t} |\bar{e}(t+1) - \bar{e}(t)|$, $\text{total\_net\_change} = \bar{e}(T) - \bar{e}(0)$, and `peak_step` $= \arg\max_t |\bar{e}(t+1) - \bar{e}(t)|$. Every tipping diagnostic is benchmarked against the $\gamma = 1.0$ linear ablation.

### 7.3 Benchmark Scenario Presets (`get_scenario_config` in `config.py`)

All five benchmark presets inherit `SimulationConfig()` defaults (`n_agents=80`, `steps=80`, `network_type="watts_strogatz"`, `avg_degree=6`, `rewire_prob=0.15`, `belief_update_mode="convex_fj"`, etc.) except for the scenario-defining parameters below:

| Parameter | `info_only` | `social_influence` | `conformity_dissent` | `combined` | `institutional_shock` |
|---|---|---|---|---|---|
| `stubbornness` ($\lambda_{\text{anchor}}$) | `0.25` | `0.15` | `0.30` | `0.20` | `0.25` |
| `social_influence` ($\lambda_{\text{soc}}$) | `0.0` | `0.60` | `0.15` | `0.35` | `0.20` |
| `info_weight` ($\lambda_{\text{info}}$) | `0.60` | `0.0` | `0.0` | `0.60` | `0.60` |
| `confidence_bound` ($\varepsilon$) | `0.35` | `0.40` | `0.35` | `0.35` | `0.35` |
| `dissent_cost` ($c$) | `0.0` | `0.0` | `3.0` | `2.5` | `3.0` |
| `norm_nonlinearity` ($\gamma$) | `4.0` | `4.0` | `4.0` | `4.0` | `4.0` |
| `signal_rate` ($\eta$) | `0.25` | `0.0` | `0.0` | `0.20` | `0.05` |
| `signal_quality` ($q$) | `0.85` | `0.85` | `0.85` | `0.85` | `0.80` |
| `true_state` ($v_{\text{true}}$) | `0.20` | `0.15` | `0.15` | `0.15` | `0.20` |
| `init_belief_mean` ($\mu_{b,0}$) | `0.75` | `0.50` | `0.32` | `0.32` | `0.32` |
| `init_belief_std` ($\sigma_{b,0}$) | `0.12` | `0.25` | `0.12` | `0.12` | `0.12` |
| `init_expression_mean` ($\mu_{e,0}$) | `None` ($e_0=b_0$) | `None` ($e_0=b_0$) | `0.85` | `0.85` | `0.85` |
| `shock_step` ($T_{\text{shock}}$) | `None` | `None` | `None` | `None` | `30` |
| `shock_type` | `"dissent_cost"` | `"dissent_cost"` | `"dissent_cost"` | `"dissent_cost"` | `"dissent_cost"` |
| `shock_cost_multiplier` ($\alpha_c$) | `0.25` | `0.25` | `0.25` | `0.25` | `0.25` |

---

## 8. Key Scientific Decision Points, Alternatives, and Recommended Defaults

| Decision Point | Alternatives Considered | Choice & Recommended Default | Scientific Rationale |
|---|---|---|---|
| **Opinion scale** | Binary $\{0, 1\}$ vs. continuous $[0, 1]$ | Continuous $b_i(t), e_i(t) \in [0, 1]$ | Allows gradual belief compromise (DeGroot/FJ/HK) and partial self-censorship (`mean_falsification_gap`) rather than forcing all-or-nothing jumps |
| **Belief update rule** | `convex_fj` vs. `bayesian_log_odds` | `convex_fj` default; `bayesian_log_odds` retained as ablation | `convex_fj` avoids $\delta$-floor clamping artifacts near $\{0,1\}$, preserves exact DeGroot/FJ/HK limits, and keeps weights directly interpretable |
| **Bounded confidence input** | Filter on $\lvert b_j - b_i \rvert$ vs. $\lvert e_j - b_i \rvert$ | Filter strictly on $\lvert e_j(t) - b_i(t) \rvert \le \varepsilon$ | Enforces the non-observability invariant: agents only hear peers' public expressions, not hidden minds |
| **Social influence vs. conformity neighborhoods** | Same $\varepsilon$-filtered set for both vs. split $\mathcal{A}_i(t)$ and $\mathcal{N}(i)$ | $\mathcal{A}_i(t)$ for private persuasion; full $\mathcal{N}(i)$ for public conformity | An agent can privately dismiss an extreme neighbor's argument ($\notin \mathcal{A}_i$) yet still face social pressure from the full local group $\mathcal{N}(i)$ |
| **Norm salience map** | Linear ($\gamma=1$), hard step threshold, or smooth $g_\gamma$ ($\gamma \ge 1$) | Smooth Hill-type $g_\gamma(m)$ with default $\gamma = 4.0$ (and $\gamma = 1.0$ ablation) | Recovers exact linear conformity at $\gamma=1$ while creating smooth S-shaped bistability for $\gamma > 1$ without discontinuous step artifacts |
| **Scheduling regime** | Asynchronous random activation vs. two-phase synchronous | Two-phase synchronous (`compute_next_state` $\to$ `commit_next_state`) | Eliminates update-order bias within steps and keeps analytical steady-state conditions exact |
| **Signal noise parameterization** | Fixed noise variance vs. quality-scaled std $\sigma_{\text{sig}}(1 - q)$ | Noise std $\sigma_{\text{sig}}(1 - q)$ (`signal_noise_scale = 0.35`) | Unifies signal precision and credibility weight $q$ monotonically: higher $q$ implies both cleaner packets and higher weight $\lambda_{\text{info}}\bar{q}_i$ |
| **Homophilic network construction** | Unconstrained SBM vs. degree-preserving $(1 \pm h)$ SBM | $p_{\text{out}} = p_{\text{avg}}(1-h)$, $p_{\text{in}} = \min(1, p_{\text{avg}}(1+h))$ | Keeps expected mean degree roughly fixed near $k$ as homophily $h$ increases, isolating segregation effects from density changes |
