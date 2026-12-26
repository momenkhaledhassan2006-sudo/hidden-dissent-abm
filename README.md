# Hidden Dissent, Visible Consensus

**An Agent-Based Model of Private Beliefs, Public Expression, and Social Change**

*Hidden Dissent, Visible Consensus* is an independent computational social-science project built with **Python 3.14**, **Mesa 3.5.5**, and **NetworkX 3.7**. It studies how private beliefs, observable public statements, heterogeneous interpersonal influence, and information diffusion interact on social networks—and when apparent public agreement persists despite private disagreement.

---

## 1. Introduction

In many social settings, what people say publicly does not match what they believe privately. A group may appear largely unanimous even while many of its members quietly disagree, because speaking against a perceived majority carries social cost. At the same time, people do not weight everyone around them equally: someone may revise a private opinion based on a trusted expert while conforming publicly to close peers or high-status hubs.

This project investigates these coupled dynamics in a stylized discrete-time agent-based model (ABM) where **private beliefs are strictly unobservable to other agents**. Agents can see only what their network neighbors express publicly, receive noisy signals about an underlying state, and update their private views and public statements synchronously over time.

---

## 2. Research Questions

The project is organized around one overarching question and three linked sub-questions:

> **Overarching Question:** Under strict non-observability of private beliefs, how do source attributes (topic-specific experience, age), directed interpersonal relationships (trust, tie strength), network position, and decoupled information reliability interact to govern when private beliefs and public expressions diverge, persist, or shift?

1. **Epistemic vs. Normative Influence Heterogeneity (RQ1):** How do differences in relevant experience, age, structural centrality, interpersonal trust, and relationship strength differentially weight private belief revision (*epistemic* influence) versus public conformity (*normative* influence), and when does this heterogeneity alter population outcomes relative to an equal-influence baseline?
2. **Decoupled Information Diffusion, Trust, and Weak Ties (RQ2):** When information accuracy, source credibility, receiver trust, and tie-dependent transmission are separated, under what network and trust structures do accurate signals fail to persuade untrusting receivers, and when do weak ties bridge segregated communities?
3. **Emergence, Persistence, and Transitions (RQ3):** Under what conditions (if any) can unequal influence, localized evidence, and social costs *generate* hidden dissent from initially aligned states ($e_i(0) = b_i(0)$), versus merely sustaining pre-existing preference falsification until social costs, information access, bridges, or influence distributions change?

---

## 3. How the Model Works

Each agent $i \in \{0, \dots, N-1\}$ resides on an undirected social graph `model.graph` (`nx.Graph`) paired with a synchronized directed relationship graph `model.relationship_graph` (`nx.DiGraph`) and carries:

- **Private belief $b_i(t) \in [0, 1]$:** Strictly internal; never read by any other agent $j \neq i$, bounded-confidence filter, or rewiring rule.
- **Immutable anchor $b_i(0) \in [0, 1]$:** The agent's initial belief (Friedkin–Johnsen anchoring).
- **Public expression $e_i(t) \in [0, 1]$:** Observable to network neighbors $j \in \mathcal{N}(i)$.
- **Individual attributes:** Synthetic normalised `age_percentile` $A_i \in (0, 1)$ and `topic_experience_score` $X_i \in (0, 1)$ (generated via a Gaussian copula with controllable correlation $\rho_{AX}$; explicitly synthetic normalised characteristics rather than demographic measurements), normalized degree centrality $C_i \in [0, 1]$, dissent cost $c_i(t) \ge 0$, and receiver epistemic susceptibility $\chi_i \ge 0$.
- **Dyadic attributes on edge $(j \to i)$:** Directed interpersonal trust $T_{ij} \in [0, 1]$ (receiver $i$'s trust in source $j$, asymmetric in general per Mayer et al., 1995) and symmetric relationship strength $R_{ij} = R_{ji} \in [0, 1]$ (shared structural tie strength per Granovetter, 1973).
- **Epistemic vs. subjective interpretation of $b_i(t)$:** When external signals about `true_state` ($v_{\text{true}} \in [0, 1]$) are active (`signal_rate > 0` and `info_weight > 0`), private beliefs represent continuous estimates of an underlying objective state and estimation accuracy is tracked via `belief_mae` and `belief_rmse`. In zero-signal scenarios (`social_influence`, `conformity_dissent`, or whenever `signal_rate == 0` or `info_weight == 0`), $v_{\text{true}}$ is inactive, $b_i(t)$ represents a subjective attitude, and `belief_mae`/`belief_rmse` are reported as `NaN` so downstream analyses do not interpret them as estimation error.

Each simulation step `HiddenDissentModel.step()` executes five synchronous phases:

1. **Decoupled signal diffusion:** Seeded agents sample `true_state` with noise proportional to $(1 - a_{\text{info}})$ and forward packets up to `signal_ttl` hops via best-weight relaxation BFS. Transmission probability $p^{\text{tx}}_{j \to i}$ depends on tie strength $R_{ij}$, while packet acceptance weight blends source credibility $\kappa_j(X_j)$ and receiver trust $T_{ij}$.
2. **Stage compute (`OpinionAgent.compute_next_state`):** Computes live epistemic ($\alpha^{\text{ep}}_{j \to i}$) and normative ($\alpha^{\text{norm}}_{j \to i}$) neighbor weights, updates private belief $b_i(t+1)$ over initial anchor, current belief, $\varepsilon$-filtered neighbors' *public* expressions, and aggregated signals, then computes public expression $e_i(t+1)$ as a compromise between $b_i(t+1)$ and the nonlinearly weighted neighborhood norm.
3. **Synchronous commit (`OpinionAgent.commit_next_state`):** Atomically commits $(b_i(t+1), e_i(t+1))$ across all agents.
4. **Optional transition shock (at `shock_step`):** Applies one of six controlled interventions (`dissent_cost`, observable `network_rewire`, `info_access`, `community_bridge`, `credibility_shift`, or `influence_redistribution`).
5. **Data collection:** Records 16 population-level metrics (`MODEL_METRIC_NAMES`, including `belief_mae` and `belief_rmse`) via `mesa.DataCollector`.

---

## 4. Mathematical Overview

For each receiver $i$ and neighbor $j$, unnormalised epistemic ($m = \text{ep}$) and normative ($m = \text{norm}$) potentials are computed live as:
$$v^m_{j \to i} = w_j^{\text{base}} \exp\!\Big(\beta^m_A f(A_j) + \beta^m_X X_j + \beta^m_T T_{ij} + \beta^m_R R_{ij} + \beta^m_C C_j\Big),$$
and normalised into attention shares $\alpha^{\text{ep}}_{j \to i}(t)$ over the bounded-confidence set $\mathcal{A}_i(t) = \{j \in \mathcal{N}(i) : |e_j(t) - b_i(t)| \le \varepsilon\}$ and $\alpha^{\text{norm}}_{j \to i}$ over all neighbors $\mathcal{N}(i)$. When all $\beta = 0$ (or all traits are uniform), this reduces identically to the equal-influence baseline.

Private beliefs update via anchored Friedkin–Johnsen convex pooling (`convex_fj`, or `weighted_logit_pooling` as a log-odds ablation):
$$b_i^{\text{det}}(t+1) = \frac{\lambda_{\text{anchor}} b_i(0) + (1 - \lambda_{\text{anchor}}) b_i(t) + \chi_i \lambda_{\text{soc}} \mathbb{I}[\mathcal{A}_i(t) \neq \emptyset]\,\bar{e}_i^{\text{att}}(t) + \lambda_{\text{info}}\bar{r}_i(t)\,\bar{s}_i(t)}{\lambda_{\text{anchor}} + (1 - \lambda_{\text{anchor}}) + \chi_i \lambda_{\text{soc}} \mathbb{I}[\mathcal{A}_i(t) \neq \emptyset] + \lambda_{\text{info}}\bar{r}_i(t)}.$$

Public expressions balance $b_i(t+1)$ against the nonlinear norm salience $g_\gamma(\bar{e}_i^{\text{norm}}(t))$ (`"hill"` default $m^\gamma / (m^\gamma + (1-m)^\gamma)$, or slope-matched `"logistic"` solving $(\kappa^*/4)/\tanh(\kappa^*/4) = \gamma$ so both curves share $g'(0.5) = \gamma$, $g(0)=0$, $g(1)=1$, and $g_1(m)=m$):
$$e_i(t+1) = \operatorname{clip}\!\left(\frac{b_i(t+1) + c_i(t)\,g_\gamma(\bar{e}_i^{\text{norm}}(t))}{1 + c_i(t)},\; 0,\; 1\right).$$

See [`docs/mathematical_model.md`](docs/mathematical_model.md) for a first-principles explanation of every symbol, worked numerical examples, and exact Python line references.

---

## 5. Experimental Design

To avoid conflating the *maintenance* of pre-existing falsification with its *spontaneous emergence*, the experimental suite separates three scenario families and eight controlled experiments using **matched random seeds** (**100 seeds** `100..199` for core, factorial, and robustness suites; **200 seeds** `100..299` for Exp 1 equal vs. heterogeneous influence):

- **Family A — Emergence (`exp5_emergence`):** Strictly aligned initialization ($e_i(0) = b_i(0)$) across symmetric, skewed, and polarized initial beliefs, crossing equal vs. heterogeneous influence, dissent cost $c \in \{0, 2.5, 4.0\}$, and localized counter-evidence vs. none.
- **Family B — Persistence (`scenarios_persistence`):** Benchmarks `info_only`, `social_influence`, `conformity_dissent` ($\mu_{b,0}=0.32, \mu_{e,0}=0.85$), and `combined` across equal vs. heterogeneous influence and Watts–Strogatz, Barabási–Albert, and homophilic SBM networks.
- **Family C — Transitions (`exp6_transitions_summary`):** Applies mid-run shocks at $T_{\text{shock}} = 30$ (`dissent_cost`, observable `network_rewire`, `info_access`, `community_bridge`, `credibility_shift`, `influence_redistribution`) against a `no_shock` control.
- **Experiments 1–4, 7, 8:** Compare `uniform` vs. `epistemic_only` vs. `normative_only` vs. `heterogeneous` influence (Exp 1); test age authority vs. topic experience across `age_effect_mode` and copula correlation $\rho_{AX}$ (Exp 2); isolate $\beta_T, \beta_R, \beta_C, \beta_X$ and test weak-tie bridging in segregated SBM ($h=0.85$) (Exp 3); cross `info_accuracy`, `info_trust_weight`, `trust_mean`, and `social_influence` (Exp 4); estimate $2^4$ factorial main and interaction effects (Exp 7); and test $\gamma \in \{1, 1.5, 2, 3, 4, 6, 8\}$, Hill vs. logistic salience, additive vs. exponential aggregation, `weighted_logit_pooling`, topologies, $N \in \{40, 80, 160\}$, and hidden-dissent threshold $\tau \in \{0.35, 0.50, 0.65\}$ (Exp 8).

---

## 6. Main Findings

| Experiment / Condition (100/200 matched seeds) | Final $\bar{b}_T$ | Final $\bar{e}_T$ | Gap $G_T$ | Hidden Dissent ($\tau=0.50$) |
|---|---:|---:|---:|---:|
| **Emergence:** `symmetric` ($c=2.5$, localized info, equal) | 0.207 | 0.077 | 0.152 | 1.1% |
| **Emergence:** `polarized` ($c=2.5$, localized info, equal) | 0.294 | 0.374 | 0.207 | 0.4% |
| **Emergence:** `symmetric` ($c=4.0$, no evidence, equal) | 0.484 | 0.460 | 0.269 | 23.1% |
| **Persistence:** `info_only` (WS, equal) | 0.400 | 0.400 | 0.000 | 0.0% |
| **Persistence:** `conformity_dissent` (WS, equal) | 0.340 | 0.834 | 0.494 | 81.4% |
| **Persistence:** `combined` (WS, equal) | 0.228 | 0.774 | 0.546 | 100.0% |
| **Persistence:** `combined` (WS, heterogeneous) | 0.239 | 0.778 | 0.538 | 98.1% |
| **Transition:** `dissent_cost` drop ($c \times 0.25$ at $t=30$, equal) | 0.222 | 0.127 | 0.095 | 0.0% |
| **Transition:** `network_rewire` (30% observable at $t=30$, equal) | 0.257 | 0.812 | 0.555 | 99.4% |
| **Transition:** `info_access` surge ($\eta=0.40$ at $t=30$, equal) | 0.244 | 0.809 | 0.564 | 100.0% |

1. **Hidden dissent rarely emerges spontaneously from aligned states:** When $e_i(0) = b_i(0)$, localized counter-evidence shifts both private beliefs and public expressions downward together ($H_T = 0.0\%$ in skewed beliefs, $0.4\%$ in polarized beliefs, $1.1\%$–$5.6\%$ in symmetric beliefs). Pre-existing public–private gaps in `conformity_dissent` and `combined` reflect **persistence** of an initial asymmetry rather than endogenous emergence.
2. **Dissent cost dominates transitions; observable rewiring and more information do not break a false consensus:** Cutting dissent cost at $t=30$ collapses public conformity (`max_cascade_velocity` $= 0.235$, $H_T = 0.0\%$), whereas 30% observable rewiring ($H_T = 99.4\%$), higher signal access ($H_T = 100.0\%$), or halving source credibility ($H_T = 99.3\%$) leave the false consensus intact because agents cannot observe private dissent.
3. **Heterogeneous influence reshapes *who* leads without overturning macro persistence (200 matched seeds):** Enabling heterogeneous weights raises outgoing epistemic Gini from `0.093` to `0.249` ($+0.1567$, $d = +10.61$), yet shifts `mean_falsification_gap` by only `-0.0082` (95% CI `[-0.0090, -0.0075]`) in `persistence_combined` and `+0.0014` in `emergence_skewed`. Across all four network configurations in Exp 7 (WS, BA, SBM persistence, and polarized SBM emergence; 100 seeds each), `age_percentile` and `relationship_strength` softmax weights have negligible independent or interaction effects ($|\text{eff}| \le 0.0024$).
4. **Trust gates accurate evidence, and tie-dependent transmission governs weak-tie bridging:** In Exp 4 (100 matched seeds), low interpersonal trust ($\mu_T = 0.15$ vs. $0.85$ at $\omega_T = 1.0, a_{\text{info}} = 0.90$) increases `belief_mae` by `+0.0986` (`0.183 -> 0.282`, $\lambda_{\text{soc}} = 0$) to `+0.1179` (`0.418 -> 0.536`, $\lambda_{\text{soc}} = 0.6$), far exceeding the `+0.0247`–`+0.0384` effect of low signal accuracy. In segregated SBM networks ($h=0.85$, Exp 3), weak cross-block bridges ($R = 0.15$) cut Block-1 exposure to `50.7%` when forwarding favors strong ties ($\theta_R = +0.6$), whereas weak-tie advantage ($\theta_R = -0.6$) restores exposure to `77.3%` (matched diff `+0.2655`, 95% CI `[+0.2072, +0.3238]`) and narrows the community belief gap (`0.512` vs. `0.594`).
5. **Hysteresis and collective transitions are robust across slope-matched Hill and logistic curves:** Matching midpoint slopes $g'(0.5) = \gamma$ via $\kappa^*(\gamma)$ yields closely aligned hysteresis areas (`2.0266` vs. `1.9792` at $\gamma = 4.0$; `2.4519` vs. `2.4515` at $\gamma = 8.0$), persistence (`0.546` vs. `0.541`, paired diff `-0.0051`, $H_T = 100.0\%$ in both), and `institutional_shock` collapse velocities (`0.235` vs. `0.234`). Tipping is governed by the local midpoint slope $\gamma$ relative to $(1+c)/c$, not by the algebraic Hill formula.

![Family A Emergence](results/figures/fig1_family_a_emergence.png)
![Family C Transitions](results/figures/fig3_family_c_transitions.png)

*(All 10 figures are saved in `results/figures/` alongside 15 CSV tables in `results/data/`; v1 outputs are archived separately in `results/legacy_v1/`.)*

---

## 7. Project Structure

```text
├── README.md
├── pyproject.toml
├── .gitignore
├── src/hidden_dissent/
│   ├── __init__.py                  # Public scientific API
│   ├── config.py                    # Validated SimulationConfig & 12 scenario presets
│   ├── network.py                   # Topologies, copula traits, DiGraph relationships, rewiring
│   ├── agent.py                     # OpinionAgent, live potentials & two-phase state updates
│   ├── model.py                     # HiddenDissentModel, decoupled BFS diffusion & 6 shock types
│   ├── metrics.py                   # 16 model metrics, slope-matched norm_salience, BC, hysteresis & jump stats
│   ├── experiments.py               # Family A/B/C & Exp 1–8 batch runners
│   ├── analysis.py                  # Seed summaries (95% t-CI, median/IQR), OLS & 10 figures
│   └── viz.py                       # Decoupled SolaraViz interactive dashboard
├── experiments/
│   ├── baseline_experiments.py      # Runner for Family A/B/C and Exp 1
│   ├── influence_experiments.py     # Runner for Exp 2, Exp 3, Exp 4, and Exp 7
│   └── sensitivity_analysis.py      # Runner for Exp 8 nonlinearity & robustness grids
├── scripts/
│   └── run_experiments.py           # Unified CLI (--quick / --full / --figures-only)
├── tests/                           # Automated pytest suite (183 passed)
├── results/
│   ├── data/                        # 15 v2 CSV tables
│   ├── figures/                     # fig1–fig10 PNG outputs
│   └── legacy_v1/                   # Archived v1 results (not comparable to v2)
└── docs/
    ├── research_question.md         # Refined research questions & critique
    ├── scientific_decisions.md      # Scientific audit & decision log (D1–D10)
    ├── mathematical_model.md        # First-principles mathematical guide & notation glossary
    ├── parameter_justification.md   # Parameter provenance table & beginner guide
    ├── code_walkthrough.md          # File-by-file Python, Mesa & NetworkX walkthrough
    ├── learning_exercises.md        # 8 progressive hands-on Python exercises
    ├── experimental_results.md      # Detailed quantitative findings across all experiments
    ├── empirical_relevance.md       # Dataset evaluation & empirical testability requirements
    ├── limitations.md               # Structural assumptions & caveats
    └── references.md                # Verified primary academic references with DOIs/URLs
```

---

## 8. Installation and Reproduction

Verified clean-venv environment: **Python `3.14.6`**, **Mesa `3.5.5`**, **NetworkX `3.7`**, **NumPy `2.5.5`**, **Pandas `3.1.2`**, **SciPy `1.18.1`**, **Matplotlib `3.11.2`**, **Solara `1.69.2`**, **Altair `6.4.0`**, **pytest `9.2.0`**.

```bash
# 1. Create and activate a virtual environment, then install in editable mode
pip install -e ".[dev]"

# 2. Run a fast 5-seed experiment check into a temporary directory
python scripts/run_experiments.py --quick --output-dir _tmp_verify

# 3. Run the full 100/200 matched-seed experimental suite and generate all CSVs and figures
python scripts/run_experiments.py --full

# 4. Regenerate figures strictly from existing CSVs in results/data/
python scripts/run_experiments.py --figures-only

# 5. Launch the interactive Solara visualization
solara run src/hidden_dissent/viz.py

# 6. Run the automated test suite (183 collected, 183 passed, 0 failed, 0 skipped)
python -m pytest -v
```

*(Test-count note: baseline `main` at `3bea4b4` had 85 passing tests—76 across the five original test files plus 9 in `tests/test_challenger_regressions.py`—and `scientific-revision` plus final release corrections add 98 new tests for 183 passing tests total.)*

Modular scripts in `experiments/` can also be run independently (e.g., `python experiments/influence_experiments.py --quick`).

---

## 9. Limitations

- **Stylized theoretical model:** Parameters such as `dissent_cost`, `norm_nonlinearity`, `beta_*`, and synthetic $(A_i, X_i, T_{ij}, R_{ij})$ distributions are exploratory modeling quantities rather than empirically calibrated psychological constants.
- **Myopic agents:** Agents take neighbors' public statements at face value inside the bounded-confidence window; they do not perform strategic inverse inference to detect preference falsification or engage in endogenous secondary sanctioning.
- **Sensitivity to midpoint slope and initial divergence:** Persistent pluralistic ignorance at default parameters depends on a steep midpoint slope $\gamma = g'(0.5)$ relative to $(1+c)/c$ and pre-existing initial divergence (`init_expression_mean=0.85`).
- **Logical sufficiency, not empirical validation:** Simulation outcomes demonstrate what follows logically from the specified update rules, not empirical prevalence in real human populations. See [`docs/limitations.md`](docs/limitations.md) and [`docs/empirical_relevance.md`](docs/empirical_relevance.md).

---

## 10. References

- Acemoglu, D., Dahleh, M. A., Lobel, I., & Ozdaglar, A. (2011). Bayesian learning in social networks. *Review of Economic Studies*, 78(4), 1201–1236. https://doi.org/10.1093/restud/rdr004
- Centola, D., Willer, R., & Macy, M. (2005). The emperor's dilemma: A computational model of self-enforcing norms. *American Journal of Sociology*, 110(4), 1009–1040. https://doi.org/10.1086/427321
- Deutsch, M., & Gerard, H. B. (1955). A study of normative and informational social influences upon individual judgment. *Journal of Abnormal and Social Psychology*, 51(3), 629–636. https://doi.org/10.1037/h0046408
- Friedkin, N. E., & Johnsen, E. C. (1990). Social influence and opinions. *Journal of Mathematical Sociology*, 15(3–4), 193–206. https://doi.org/10.1080/0022250X.1990.9990069
- Granovetter, M. S. (1973). The strength of weak ties. *American Journal of Sociology*, 78(6), 1360–1380. https://doi.org/10.1086/225469
- Hegselmann, R., & Krause, U. (2002). Opinion dynamics and bounded confidence: Models, analysis and simulation. *Journal of Artificial Societies and Social Simulation*, 5(3), 2. https://www.jasss.org/5/3/2.html
- Hovland, C. I., Janis, I. L., & Kelley, H. H. (1953). *Communication and persuasion: Psychological studies of opinion change*. Yale University Press.
- Kuran, T. (1989). Sparks and prairie fires: A theory of unanticipated political revolution. *Public Choice*, 61(1), 41–74. https://doi.org/10.1007/BF00116762
- Kuran, T. (1995). *Private truths, public lies: The social consequences of preference falsification*. Harvard University Press.
- Mayer, R. C., Davis, J. H., & Schoorman, F. D. (1995). An integrative model of organizational trust. *Academy of Management Review*, 20(3), 709–734. https://doi.org/10.5465/amr.1995.9508080335
- McPherson, M., Smith-Lovin, L., & Cook, J. M. (2001). Birds of a feather: Homophily in social networks. *Annual Review of Sociology*, 27, 415–444. https://doi.org/10.1146/annurev.soc.27.1.415
