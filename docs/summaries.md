# Project Summaries: *Hidden Dissent, Visible Consensus*

Four summary formats tailored to different audiences and time budgets, all grounded in the implemented Mesa 3.5 model (`src/hidden_dissent/`), its verified equations (`docs/model_specification.md`), and the 20-seed simulation outputs (`results/`).

---

## 1. 60–90 Second Elevator Pitch (~175 words)

In organizations, online groups, and political systems, people often comply outwardly with a consensus they reject privately. Standard data-analytics and classic opinion-dynamics models usually miss this gap because they treat what people say or click as a direct readout of what they think.

*Hidden Dissent, Visible Consensus* is a Python/Mesa agent-based model that strictly separates **unobservable private beliefs** from **observable public expressions** on a social network. Private beliefs evolve by combining Friedkin–Johnsen anchoring to initial dispositions, bounded-confidence attention over neighbors' public statements, and multi-hop external evidence diffusion. Public expressions then solve a myopic trade-off between expressive integrity and reputational dissent cost under a tunable norm-salience exponent $\gamma$.

Across 20-seed controlled experiments (`N = 80`), linear conformity ($\gamma = 1$) converges to a single equilibrium with zero hysteresis, whereas nonlinear threshold conformity ($\gamma = 4$) sustains widespread pluralistic ignorance ($\bar{e}_T \approx 0.775$ despite $\bar{b}_T \approx 0.230$), exhibits strong hysteresis ($\Delta_{\text{hyst}} = 2.098$), and collapses abruptly when dissent costs fall. The project pairs reproducible batch sweeps and 76 automated tests with a decoupled Solara dashboard.

---

## 2. 3-Minute Structured Explanation (~425 words)

**The Puzzle:** When we see near-unanimous public support for a norm or policy, how do we tell genuine consensus apart from *pluralistic ignorance*—a state where most individuals quietly disagree but keep quiet to avoid social penalties? Classic linear opinion models (DeGroot; Friedkin–Johnsen) and bounded-confidence models (Deffuant; Hegselmann–Krause) assume agents observe and express their true internal states. Political economy models like Timur Kuran's preference falsification separate private preferences from public expression, yet rarely couple that distinction with bounded-confidence attention and multi-hop evidence diffusion on explicit network topologies.

**Model Architecture:** Built in Mesa 3.5 using synchronous two-phase execution (`compute_next_state` then `commit_next_state`), each agent on a graph carries two distinct numbers in $[0, 1]$: an unobservable private belief $b_i(t)$ and an observable public expression $e_i(t)$. Crucially, agents never read neighbors' private beliefs—neither during belief updates nor during network rewiring.

- **Private belief update:** Agents blend their initial disposition $b_i(0)$ (weighted by stubbornness $\lambda_{\text{anchor}}$), current belief $b_i(t)$, an influence-weighted mean of neighbors' *public* expressions within bounded-confidence radius $|e_j(t) - b_i(t)| \le \varepsilon$, and noisy external signals diffused via breadth-first search with hop decay. Both a canonical convex rule (`convex_fj`) and an alternative `bayesian_log_odds` rule are implemented.
- **Public expression update:** Each connected agent maximizes a quadratic trade-off between matching its updated private belief and matching a Hill-type norm-salience curve $g_\gamma(\bar{e}_i^{\text{norm}}(t)) = \frac{m^\gamma}{m^\gamma + (1-m)^\gamma}$ weighted by dissent cost $c_i(t)$.

**Key 20-Seed Findings:** Across 20 independent seeds (`N = 80`, `T = 80`):
1. **Evidence vs. Conformity:** In the `combined` regime, counter-evidence lowers mean private belief to $0.230$, yet conformity ($c = 2.5, \gamma = 4$) holds public expression at $0.775$, leaving $99.8\%$ of agents in hidden dissent.
2. **Genuine Nonlinearity vs. Linear Artifacts:** At $\gamma = 1$, high and low expression initializations converge to the same curve (hysteresis area $0.000014$). At $\gamma = 4$, independent branches produce hysteresis area $2.098$, and near $c = 1.5$ Sarle's bimodality coefficient spikes to $0.997$ ($> 5/9$) alongside seed susceptibility $\chi = 1.434$.
3. **Institutional vs. Rewiring Shocks:** Cutting dissent costs by $75\%$ at step $30$ collapses public consensus to $0.129$ (cascade velocity $0.230$). By contrast, rewiring $30\%$ of edges toward similar *public* expressions leaves consensus trapped at $0.816$ because conformity masks who actually disagrees.

**Scope & Limits:** This is a stylized theoretical laboratory, not an empirically calibrated forecast. All parameters are dimensionless, agents optimize myopically without strategic foresight, and simulations establish logical sufficiency rather than empirical proof.

---

## 3. 5-Minute Deeper Technical Briefing (~695 words)

*Hidden Dissent, Visible Consensus* synthesizes four established mechanisms—Friedkin–Johnsen anchoring, Hegselmann–Krause bounded confidence, multi-hop noisy signal diffusion, and Kuran-style preference falsification—into a minimal Mesa 3.5 system designed around strict **non-observability of private beliefs** and **ablation-based verification**.

### Mathematical Formulation & Execution Order

Consider $N$ agents indexed $i \in \{0, \dots, N-1\}$ on an undirected simple graph $G = (V, E)$. Each step executes synchronously in five phases (`HiddenDissentModel.step` in `src/hidden_dissent/model.py`):
1. **Within-step BFS signal diffusion (`_diffuse_signals`):** When $\eta > 0$ and $\lambda_{\text{info}} > 0$, seed nodes (selected randomly, by degree hubs, or fixed at node `0`) receive a packet $s = \operatorname{clip}(v_{\text{true}} + \xi, 0, 1)$ with $\xi \sim \mathcal{N}(0, (\sigma_{\text{sig}}(1-q))^2)$ and initial quality $q$. Each packet propagates via BFS up to `signal_ttl` hops using a per-packet `visited` set, forwarding with probability $p_{\text{tx}} q_{\text{eff}}$ and attenuating quality by $\delta_{\text{hop}}$.
2. **Compute phase (`compute_next_state`):** Agents aggregate positive-quality signals ($\bar{q}_i = \max q_{\text{eff}}$, $\bar{s}_i = \sum q_{\text{eff}}s / \sum q_{\text{eff}}$, $w_{\text{info},i} = \lambda_{\text{info}}\bar{q}_i$) and filter neighbor *public* expressions within $|e_j(t) - b_i(t)| \le \varepsilon$ to form $\mathcal{A}_i(t)$. Because $w_{\text{anchor}} + w_{\text{self}} = \lambda_{\text{anchor}} + (1 - \lambda_{\text{anchor}}) = 1$, the weight sum $W_i(t) \ge 1$ never vanishes. The canonical `convex_fj` update takes the normalized convex combination of $b_i(0)$, $b_i(t)$, $\bar{e}_i^{\text{att}}(t)$, and $\bar{s}_i(t)$; `bayesian_log_odds` takes the same weighted average in $\delta$-clipped ($\delta = 10^{-4}$) log-odds space while short-circuiting zero-weight terms. Public expression then maximizes $U_i(e) = -\frac{1}{2}(e - b_i(t+1))^2 - \frac{c_i(t)}{2}(e - g_\gamma(\bar{e}_i^{\text{norm}}(t)))^2$ over the **entire** neighborhood $\mathcal{N}(i)$, yielding $e_i(t+1) = \frac{b_i(t+1) + c_i(t) g_\gamma(\bar{e}_i^{\text{norm}}(t))}{1 + c_i(t)}$.
3. **Commit phase (`commit_next_state`):** Atomically writes staged states, eliminating activation-order bias.
4. **Shock phase (`_apply_shock` at $t = T_{\text{shock}}$):** Multiplies `dissent_cost` by $\alpha_c$ or rewires `shock_rewire_fraction` of edges using *only* `public_expression` distances.
5. **Data collection:** Records 9 model-level metrics and agent states.

### Decoupled Interactive Visualization & 20-Seed Quantitative Results

A 76-test `pytest` suite verifies hand-computed update steps, limiting regimes ($c_i = 0$, $\lambda_{\text{soc}} = 0$, $\eta = 0$, $\lambda_{\text{anchor}} = 1$, isolated singletons, $N = 1$), `mesa.batch_run` seed parity, UI/model decoupling, and **adversarial privacy invariance** (scrambling neighbors' private and initial beliefs leaves focal updates bit-for-bit identical). Meanwhile, `src/hidden_dissent/viz.py` provides a `SolaraViz` dashboard strictly decoupled from batch sweeps: it renders the network colored only by `public_expression` alongside an explicitly labeled observer-only private-vs-public diagnostic panel and live signal-transfer arrows.

Across 20-seed ensembles (`N = 80`, `steps = 80`), five key results stand out:
- **Benchmark regimes:** `info_only` and `social_influence` produce $0.000$ falsification gap; `conformity_dissent` sustains $\bar{e}_T = 0.835$ vs. $\bar{b}_T = 0.345$ ($80.7\%$ hidden dissent); `combined` drives $\bar{b}_T$ down to $0.230$ via evidence while maintaining $\bar{e}_T = 0.775$ ($99.8\%$ hidden dissent).
- **Nonlinearity diagnostics:** Under linear conformity ($\gamma = 1$), `hysteresis_area` is $0.000014$, $BC \le 0.503$, and hidden dissent vanishes ($0.000$ across $c \in [0, 4]$). Under $\gamma = 4$, `hysteresis_area` rises to $2.098$; below $c = 1.0$, counter-evidence pulls $\bar{e}_T$ to $0.080$, whereas right at the critical threshold $c = 1.5$, $BC$ jumps to $0.997$ and susceptibility $\chi$ spikes to $1.434$ (compared to $\le 0.0012$ for $\gamma = 1$) as seeds split between attractors before locking onto the upper falsified branch ($\bar{e}_T \ge 0.734$) for $c \ge 2.0$.
- **2D trade-off & informational conformity:** In the $7 \times 7$ `dissent_cost` $\times$ `signal_quality` grid, high signal quality ($q = 0.95$) breaks conformity at moderate cost ($c = 1.333$: $\bar{e}_T = 0.066$ vs. $0.769$ at $q = 0.10$) but cannot break it once $c \ge 2.0$. Conversely, widening $\varepsilon$ from $0.20$ to $1.00$ while raising $\lambda_{\text{soc}}$ to $1.0$ pulls private beliefs *up* from $0.206$ to $0.635$, showing how uncritical listening lets false public norms persuade private minds.
- **Null topology effect & OAT ranking:** Under random seeding (`combined`), Erdős–Rényi, Watts–Strogatz, Barabási–Albert, homophilic SBM ($h \in [0, 0.9]$), and unequal weights (`uniform`, `degree`, `lognormal`) all yield nearly identical gaps ($0.541$–$0.548$), highlighting that topology alone does not override high uniform conformity without targeted shocks or seeding. In $\pm 20\%$ OAT sensitivity on `mean_falsification_gap`, `dissent_cost` ($0.420$) and `confidence_bound` ($0.229$) dominate. Both `convex_fj` and `bayesian_log_odds` agree qualitatively across ablations (`combined` gap $0.545$ vs. $0.570$).

---

## 4. 1-Page Executive / Research Summary (~475 words)

### *Hidden Dissent, Visible Consensus*: Agent-Based Synthesis of Private Beliefs, Public Expression, and Norm Cascades

**Motivation:** Apparent consensus in social and organizational systems frequently masks widespread private disagreement. Standard empirical summaries and linear opinion-dynamics models equate observed expression with internal belief, leaving them unable to explain why seemingly unanimous norms persist under private skepticism or why they occasionally collapse after modest institutional shifts.

**Model Design:** Implemented in Python 3.14 and Mesa 3.5 (`src/hidden_dissent/`), the model places $N$ agents on an undirected network (Erdős–Rényi, Watts–Strogatz, Barabási–Albert, or degree-preserving homophilic SBM) and enforces a strict architectural separation between **unobservable private belief** $b_i(t) \in [0, 1]$ and **observable public expression** $e_i(t) \in [0, 1]$. Each synchronous step executes five phases: (1) multi-hop BFS signal diffusion around a true state $v_{\text{true}}$ with quality-scaled noise and per-hop decay $\delta_{\text{hop}}$; (2) private belief updating combining Friedkin–Johnsen anchoring ($\lambda_{\text{anchor}}$), bounded-confidence attention over neighbors' *public* expressions ($|e_j(t) - b_i(t)| \le \varepsilon$), and received signals—implemented in both canonical `convex_fj` and `bayesian_log_odds` modes; (3) public expression best response $e_i(t+1) = \frac{b_i(t+1) + c_i(t) g_\gamma(\bar{e}_i^{\text{norm}}(t))}{1 + c_i(t)}$ against the full neighborhood's Hill-transformed norm $g_\gamma(m) = \frac{m^\gamma}{m^\gamma + (1-m)^\gamma}$; (4) optional institutional cost or observable-only rewiring shocks at $T_{\text{shock}}$; and (5) metric collection.

**Verification:** A 76-test `pytest` suite confirms exact hand-calculated update steps, analytical limits ($c_i = 0$, $\lambda_{\text{soc}} = 0$, $\eta = 0$, $\lambda_{\text{anchor}} = 1$, $N = 1$), `mesa.batch_run` seed parity, UI/model decoupling, and adversarial privacy invariance (permuting neighbors' private beliefs produces bit-for-bit identical trajectories).

**20-Seed Experimental Findings (`N = 80`, `T = 80`):**
- **Sustained Pluralistic Ignorance:** In `combined` ($c=2.5, \gamma=4, q=0.85$), incoming evidence lowers mean private belief to $0.230$, yet conformity keeps public expression at $0.775$ (falsification gap $0.545$, hidden dissent $99.8\%$).
- **Genuine Nonlinearity & Hysteresis:** Removing S-shaped norm salience ($\gamma = 1$) eliminates bistability (`hysteresis_area` $= 0.000014$, susceptibility $\chi \le 0.0012$). At $\gamma = 4$, independent high/low initializations produce `hysteresis_area` $= 2.098$, with Sarle's bimodality coefficient spiking to $0.997$ and susceptibility to $1.434$ at $c = 1.5$.
- **Shock Asymmetry, Attention Feedback & Robustness:** A $75\%$ dissent-cost drop at step $30$ collapses public consensus to $0.129$ (`max_cascade_velocity` $= 0.230$), whereas rewiring $30\%$ of ties toward similar *public* expressions leaves consensus trapped at $0.816$. Meanwhile, widening $\varepsilon$ to $1.0$ with high $\lambda_{\text{soc}}$ lets false public statements pull private beliefs up to $0.635$. Under random seeding, network family and unequal weights alone alter final gaps by less than $0.007$. Across $\pm 20\%$ OAT perturbations, `dissent_cost` ($0.420$) and `confidence_bound` ($0.229$) carry the largest normalized sensitivity on the falsification gap, and switching from `convex_fj` to `bayesian_log_odds` preserves the same qualitative pattern (`combined` gap $0.545$ vs. $0.570$).

**Limitations:** The model is stylized and uncalibrated to empirical datasets; parameters are dimensionless, agents optimize myopically without strategic inference or secondary peer sanctioning, and simulation outputs demonstrate logical sufficiency within the model's rules rather than empirical proof.
