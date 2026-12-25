# Experimental Results and Scientific Interpretation

This report summarizes the v2 controlled experimental programme stored in `results/data/*.csv` and plotted in `results/figures/*.png` (20 random seeds `100..119` for Family A/B/C and Experiments 1–4; 15 random seeds `100..114` for Experiments 7–8). Every reported mean, 95% confidence interval, and sensitivity statistic comes directly from those saved CSV files.

*(Historical note: v1 outputs from commit `3bea4b4` are archived in `results/legacy_v1/` and are not comparable to v2 because v1 initialized `conformity_dissent` and `combined` with pre-existing divergence without testing aligned emergence, used single-scalar `signal_quality`, and lacked directed dyadic trust and relationship strength.)*

---

## Executive Summary

- **What was the most important finding?**  
  In this model, widespread hidden dissent (a skeptical private majority publicly endorsing the opposite stance) **persists strongly** once established (`hidden_dissent_fraction` $H_T = 0.999$, `mean_falsification_gap` $G_T = 0.546$), **collapses only when dissent costs fall** ($G_T: 0.550 \to 0.097$), and **does not spontaneously emerge from aligned initial states** ($e_i(0) = b_i(0)$) when localized truth-tracking counter-evidence is present ($H_T \le 0.013$). Separately, **social influence ($\lambda_{\text{soc}}$) and trust-gated signal acceptance ($\omega_T, \mu_T$) override objective signal accuracy ($a_{\text{info}}$)**, while **weak inter-community bridges choke off information flow when forwarding favors strong ties ($\theta_R > 0$)**.

- **Which mechanism had the strongest effect?**  
  **Conformity cost ($c$) paired with steep norm salience ($g_\gamma$)** had the largest effect on public expression and falsification: sweeping $c \in [0, 4]$ under Hill $\gamma=4$ shifts $G_T$ from $0.000$ to $0.635$ (normalized OAT sensitivity $= 0.728$), and cutting $c \times 0.25$ at $T_{\text{shock}}=30$ is the *only* transition shock that collapses false consensus. For private beliefs (Exp 4), **social conformity ($\lambda_{\text{soc}}$)** ($\Delta \bar{b}_T = 0.239$) and **trust-gated evidence acceptance ($\omega_T=1, \mu_T=0.15$ vs. $0.85$)** ($\Delta \bar{b}_T = 0.119$) far outweighed objective signal accuracy ($\Delta \bar{b}_T = 0.023$).

- **Which mechanisms barely mattered?**  
  **Softmax influence-weight heterogeneity ($\beta_A, \beta_X, \beta_T, \beta_R, \beta_C$) alone barely altered population-level averages** in dense, well-mixed networks. In the $2^4$ factorial design (Exp 7), every main effect and two-way interaction of $(\beta_T, \beta_X, \beta_A, \beta_R) \in \{0, 1.5\}^4$ shifted `mean_falsification_gap` by less than $0.008$ in `persistence_combined` and less than $0.005$ in `emergence_polarized`. Similarly, **mid-run network rewiring, credibility halving, community bridging, and influence redistribution** barely shifted locked-in public consensus when dissent costs remained high (Family C).

- **Did heterogeneous influence change the conclusions?**  
  **No at the population-mean level; yes at the dyadic/structural level.** Enabling `HETEROGENEOUS_PRESET` raised outgoing epistemic influence concentration sharply (Gini `0.090` $\to$ `0.246`) and dictated *which* individuals held local weight (Exp 2: inexperienced older vs. experienced younger dominance flipped from `1.000` to `0.000` across age-effect assumptions). However, macro falsification gaps changed by only $\approx 0.001$–$0.012$ unless heterogeneity entered *signal acceptance* ($\omega_T > 0$) or *segregated tie-modulated forwarding* ($\theta_R$).

- **Did hidden dissent emerge from aligned initial conditions?**  
  **Not as population-wide pluralistic ignorance when counter-evidence was active.** With $e_i(0) = b_i(0)$ and localized signals around $v_{\text{true}} = 0.15$ (Exp 5 / Family A), $H_T$ remained $0.000$–$0.013$ across symmetric, skewed, and polarized belief distributions (at $c = 2.5$ or $4.0$); public expressions merely undershot private beliefs on the *same* side of $0.5$ ($G_T = 0.115$–$0.262$). Moderate opposing-side dissent ($H_T = 0.154$ at $c=2.5$; $0.232$ at $c=4.0$) emerged *only* when initial beliefs were centered symmetrically at $\mu_{b,0}=0.50$ ($\sigma=0.25$) **with zero external evidence**, allowing random local majorities on opposite sides of $0.5$ to amplify.

- **What happened when dissent costs changed?**  
  In Family C (`institutional_shock`), multiplying $c_i$ by $0.25$ at step 30 ($3.0 \to 0.75$) triggered a rapid public cascade (`max_cascade_velocity = 0.236`): $\bar{e}$ dropped from $0.814$ (step 30) to $0.129$ (step 80), $G_T$ collapsed from $0.550$ to $0.097$, and $H_T$ dropped to $0.000$. By contrast, an eightfold `info_access` surge ($\eta: 0.05 \to 0.40$) shifted private beliefs further down ($\bar{b}: 0.265 \to 0.246$) while *increasing* falsification ($G_T = 0.563, H_T = 1.000$).

- **Were nonlinear effects robust?**  
  **Partially—qualitatively robust across graph topologies and $N$, but fragile to the choice of S-curve slope.** Persistence in `combined` held almost identically across ER, WS, BA, and SBM and across $N \in \{40, 80, 160\}$ ($G_T \in [0.531, 0.549]$). However, under Hill salience $g_\gamma$, hysteresis disappeared at $\gamma = 1$ (`hysteresis_area = 0.0000`) and grew from $0.2738$ ($\gamma=1.5$) to $2.4520$ ($\gamma=8.0$). Crucially, switching `norm_salience_mode` from `"hill"` to `"logistic"` ($\kappa_\gamma = 2\gamma$) at default parameters ($c=2.5, \gamma=4.0$) **destroyed the false-consensus lock-in completely** ($\bar{e}_T: 0.774 \to 0.049$, $H_T: 0.999 \to 0.000$).

- **Which findings were sensitive to the chosen assumptions?**  
  1. Bistability and tipping thresholds ($c^*, \gamma^*$) depend directly on the local derivative $g'(0.5)$ (`hill` vs. `logistic`).  
  2. `hidden_dissent_fraction` depends on the threshold $\tau$ (`conformity_dissent`: $0.595$ at $\tau=0.35$, $0.810$ at $\tau=0.50$, $0.974$ at $\tau=0.65$).  
  3. Signal exposure drops from $0.985$ (`random` seeding) to $0.071$–$0.074$ (`fixed` single-node seeding).

- **What does the model actually contribute?**  
  It provides a transparent computational testbed enforcing strict private-belief non-observability across bounded-confidence updating, decoupled multi-hop signal diffusion, and normative conformity. Its main scientific value is **negative and diagnostic as much as positive**: it clarifies why pluralistic ignorance in this class of models requires pre-existing asymmetry or absence of counter-evidence rather than emerging automatically, shows why interpersonal influence weights alone rarely shift aggregate consensus unless coupled to trust-gated evidence or bridge bottlenecks, and identifies exact functional boundaries where tipping behavior breaks down.

---

## Detailed Answers to the 12 Evaluation Questions (Part 10)

### 1. Exact Research Question
How do source attributes (topic-specific experience $X_j$, age $A_j$), directed interpersonal relationships (trust $T_{ij}$, tie strength $R_{ij}$), structural centrality ($C_j$), and decoupled information reliability interact under strict non-observability of private beliefs to govern when private beliefs and public expressions diverge, persist, or shift? (`docs/research_question.md`)

### 2. Mechanisms Represented
1. **Private belief updating:** Friedkin–Johnsen anchoring ($\lambda_{\text{anchor}}$ on $b_i(0)$) + bounded-confidence attention ($\lvert e_j(t) - b_i(t) \rvert \le \varepsilon$) weighted by $\alpha^{\text{ep}}_{j \to i}(t)$ + susceptibility $\chi_i$ + decoupled external evidence (`convex_fj` or `weighted_logit_pooling`).
2. **Public expression best response:** Quadratic compromise between honesty ($b_i(t+1)$) and conformity ($c_i(t)$ toward $g_\gamma(\bar{e}_i^{\text{norm}}(t))$, weighted by $\alpha^{\text{norm}}_{j \to i}$).
3. **Decoupled 5-stage signal diffusion:** Accuracy ($a_{\text{info}}$), source credibility ($\kappa_j$), receiver trust ($T_{ij}$), tie-modulated forwarding ($p^{\text{tx}}_{j\to i}(R_{ij})$), and best-weight relaxation BFS exposure.
4. **Mid-run transition shocks:** Changes to $c_i$, observable expression-based rewiring, information access, cross-block bridges, credibility, or influence redistribution.

### 3. Why These Mechanisms Were Selected
They represent the minimal set required to test Deutsch & Gerard's (1955) epistemic vs. normative split, Kuran's (1995) preference falsification, Granovetter's (1973) weak-tie bridging, and Hovland/Mayer trust-vs-expertise distinctions inside one privacy-preserving dynamical system without adding speculative multi-stage game theory or unmotivated demographic traits (`docs/scientific_decisions.md`).

### 4–5. Literature-Supported vs. Exploratory Assumptions
- **Literature-supported mechanisms:** FJ anchoring (Friedkin & Johnsen, 1990), bounded confidence (Hegselmann & Krause, 2002), epistemic/normative split (Deutsch & Gerard, 1955), preference falsification (Kuran, 1995), weak ties (Granovetter, 1973), trustworthiness & credibility (Mayer et al., 1995; Pornpitakpan, 2004).
- **Exploratory choices:** Continuous $[0,1]$ quadratic conformity formula, Hill/logistic $g_\gamma(m)$ salience curves, softmax $\beta$ aggregation, best-weight BFS diffusion, and all synthetic attribute distributions and numerical defaults (`docs/parameter_justification.md`, `docs/references.md`).

---

### 6–7. Experiments Performed and Actual Quantitative Results

#### Family A: Emergence from Aligned Initial States ($e_i(0) = b_i(0)$, Exp 5, `exp5_emergence.csv`)
At $t=0$, $G_0 = 0.0000$ in every run ($N=80$, 20 seeds):

| Belief Distribution | Counter-Evidence | Influence Regime | $c$ | $\bar{b}_T$ | $\bar{e}_T$ | $G_T$ [95% CI] | $H_T$ ($\tau=0.50$) | Bipolarity |
|---|---|---|---|---|---|---|---|---|
| `symmetric` ($\mu=0.50$) | `localized` ($\eta=0.20$) | `equal` | 0.0 | 0.276 | 0.276 | 0.000 [0.000, 0.000] | 0.000 | 0.000 |
| `symmetric` ($\mu=0.50$) | `localized` ($\eta=0.20$) | `equal` | 2.5 | 0.202 | 0.058 | 0.144 [0.142, 0.146] | 0.000 | 0.000 |
| `symmetric` ($\mu=0.50$) | `localized` ($\eta=0.20$) | `heterogeneous` | 2.5 | 0.207 | 0.059 | 0.148 [0.146, 0.149] | 0.004 | 0.002 |
| `symmetric` ($\mu=0.50$) | `localized` ($\eta=0.20$) | `heterogeneous` | 4.0 | 0.206 | 0.056 | 0.168 [0.159, 0.176] | 0.013 | 0.008 |
| `symmetric` ($\mu=0.50$) | `none` ($\eta=0.0$) | `equal` | 2.5 | 0.469 | 0.428 | 0.228 [0.219, 0.236] | 0.154 | 0.253 |
| `symmetric` ($\mu=0.50$) | `none` ($\eta=0.0$) | `equal` | 4.0 | 0.484 | 0.438 | 0.275 [0.264, 0.286] | 0.232 | 0.285 |
| `symmetric` ($\mu=0.50$) | `none` ($\eta=0.0$) | `heterogeneous` | 2.5 | 0.450 | 0.375 | 0.234 [0.225, 0.242] | 0.169 | 0.262 |
| `skewed` ($\mu=0.35$) | `localized` | `equal` | 2.5 | 0.161 | 0.046 | 0.115 [0.114, 0.117] | 0.000 | 0.000 |
| `skewed` ($\mu=0.35$) | `none` | `equal` | 4.0 | 0.196 | 0.039 | 0.157 [0.153, 0.161] | 0.086 | 0.069 |
| `polarized` (0.25 vs 0.75) | `localized` | `equal` | 2.5 | 0.293 | 0.372 | 0.207 [0.195, 0.220] | 0.002 | 0.081 |
| `polarized` (0.25 vs 0.75) | `none` | `equal` | 2.5 | 0.499 | 0.501 | 0.095 [0.091, 0.099] | 0.005 | 0.543 |

**Interpretation:** When counter-evidence ($v_{\text{true}}=0.15$) is present, public expression tracks private skepticism downward and overshoots toward $0.05$, producing a same-side magnitude gap ($G_T \approx 0.115$–$0.262$) with virtually zero hidden dissent on the opposite side of $0.5$ ($H_T \le 0.013$). Only symmetric initial dispersion around $0.50$ *without* external evidence yields moderate local hidden dissent ($H_T = 0.154$–$0.232$).

#### Family B: Persistence of Pre-Existing Divergence (`scenarios_persistence.csv`)
When initialized with $\mu_{b,0}=0.32, \mu_{e,0}=0.85$ (20 seeds):
- `info_only` ($c=0$, WS): $\bar{b}_T = 0.399, \bar{e}_T = 0.399, G_T = 0.000, H_T = 0.000$, `directional_agreement = 1.000`.
- `social_influence` ($c=0$, WS): $\bar{b}_T = 0.491, \bar{e}_T = 0.491, G_T = 0.000, H_T = 0.000$, `public_expression_concentration = 0.977` (demonstrating high concentration around uncertainty $0.5$, not directional consensus).
- `conformity_dissent` (WS): `equal` and `heterogeneous` yield $\bar{b}_T = 0.345, \bar{e}_T = 0.835, G_T = 0.490$ $[0.487, 0.494]$, $H_T = 0.807$; BA gives $G_T = 0.496, H_T = 0.828$; SBM gives $G_T = 0.491, H_T = 0.807$.
- `combined` (WS): `equal` gives $\bar{b}_T = 0.229, \bar{e}_T = 0.775, G_T = 0.546$ $[0.543, 0.548]$, $H_T = 0.999$; `heterogeneous` gives $\bar{b}_T = 0.245, \bar{e}_T = 0.780, G_T = 0.534$ $[0.532, 0.537]$, $H_T = 0.975$ (nearly identical on BA and SBM).

#### Family C: Mid-Run Transitions at $T_{\text{shock}} = 30$ (Exp 6, `exp6_transitions_summary.csv`)
| Condition (`equal` unless noted) | Step 30 $\bar{e}_{30}$ | Step 80 $\bar{b}_T$ | Step 80 $\bar{e}_T$ | $G_T$ [95% CI] | $H_T$ | $v_{\max}$ |
|---|---|---|---|---|---|---|
| `no_shock` | 0.814 | 0.267 | 0.815 | 0.548 [0.544, 0.552] | 0.985 | 0.022 |
| `dissent_cost` ($c \times 0.25$) | 0.814 | 0.226 | **0.129** | **0.097** [0.095, 0.098] | **0.000** | **0.236** |
| `dissent_cost` (`heterogeneous`) | 0.819 | 0.228 | **0.130** | **0.097** [0.096, 0.099] | **0.000** | **0.230** |
| `info_access` ($\eta: 0.05 \to 0.40$) | 0.814 | 0.246 | 0.809 | 0.563 [0.562, 0.565] | 1.000 | 0.022 |
| `network_rewire` (30% observable) | 0.814 | 0.259 | 0.813 | 0.553 [0.550, 0.557] | 0.992 | 0.022 |
| `credibility_shift` ($\kappa_0 \times 0.5$) | 0.809 | 0.267 | 0.815 | 0.548 [0.546, 0.550] | 0.989 | 0.025 |
| `influence_redistribution` (`het.`) | 0.811 | 0.256 | 0.812 | 0.556 [0.554, 0.558] | 0.996 | 0.024 |
| `community_bridge_control` (SBM) | 0.814 | 0.361 | 0.814 | 0.453 [0.451, 0.456] | 0.663 | 0.015 |
| `community_bridge` (+12 bridges, SBM) | 0.814 | 0.357 | 0.814 | 0.457 [0.454, 0.459] | 0.691 | 0.015 |

*(Note: in `community_bridge` and `community_bridge_control`, `community_belief_gap` stays $0.278$ vs. $0.281$.)*

#### Experiment 1: Equal vs. Heterogeneous Influence (`exp1_equal_vs_heterogeneous.csv`)
- Under `random` seeding (`persistence_combined`), `uniform`, `normative_only`, `epistemic_only`, and `heterogeneous` all reach $98.5\%$ mean exposure by step 1 (`t50 = 1.0`). Outgoing Epistemic Gini rises from `0.090` (`uniform`/`normative_only`) to `0.244` (`epistemic_only`/`heterogeneous`), and Normative Gini rises from `0.090` to `0.179`. Yet $G_T$ shifts only from `0.546` (`uniform`) to `0.534` (`heterogeneous`), and `mean_belief_shift` from `0.098` to `0.084`.
- Under `fixed` node-0 seeding (`persistence_combined`), `mean_exposure` drops to `0.074` (`uniform`) / `0.071` (`heterogeneous`), reaching 50% cumulative exposure at step `47.2` vs. `45.2`, with nearly identical $G_T$ (`0.453` vs. `0.452`) and `mean_belief_shift` (`0.059` vs. `0.058`). In `emergence_skewed` under `fixed` seeding, `heterogeneous` reaches 50% exposure slower (`54.1` vs. `43.9`) with $G_T = 0.137$ vs. $0.133$.

#### Experiment 2: Age vs. Topic-Specific Experience (`exp2_age_vs_expertise.csv`)
- **Dyadic / node-level influence:** When $\beta_A = \beta_X = 2.0$ and $\rho_{AX} = 0.0$:
  - `age_effect_mode="zero"`: experienced younger agents ($A \le 0.35, X \ge 0.65$) hold mean outgoing epistemic share `1.555` vs. `0.525` for inexperienced older agents ($A \ge 0.65, X \le 0.35$); older inexperienced agents dominate in **0%** of seeds (`rX = +0.915`, `rA = -0.063`).
  - `age_effect_mode="negative"`: experienced younger hold `2.226` vs. `0.271` (**0%** older dominance).
  - `age_effect_mode="inverted_u"`: experienced younger hold `1.263` vs. `0.406` (**0%** older dominance).
  - `age_effect_mode="positive"`: the two effects cancel roughly evenly (`0.867` vs. `0.893`, **50%** older dominance). When $\beta_A=2.0, \beta_X=0.0$ (`positive`), inexperienced older agents dominate **100%** of runs (`1.520` vs. `0.528`, `rA = +0.909`).
- **Collinearity ($\rho_{AX}$):** Even when $\beta_A = 0.0$ (`zero` age effect) and $\beta_X = 2.0$, setting $\rho_{AX} = +0.7$ induces a spurious correlation between age and epistemic influence ($r_A = +0.587$), while $\rho_{AX} = -0.7$ induces $r_A = -0.640$.
- **Aggregate belief impact:** Across all 18 cells, `mean_belief_shift` varies within a narrow band `0.091`–`0.098` and $G_T$ within `0.540`–`0.546`.

#### Experiment 3: Mechanism Isolation & Weak-Tie Bridging (`exp3_trust_relationship_weakties.csv`)
- **Single-mechanism isolation (`persistence_combined`):** `uniform` ($G_T=0.546$, shift $=0.098$), `beta_C_only` ($0.545, 0.098$), `beta_R_only` ($0.545, 0.098$), `beta_X_only` ($0.540, 0.091$), `beta_T_only` ($0.537, 0.086$), `all_combined` ($0.534, 0.084$). In `emergence_skewed`, all six variants yield $G_T \in [0.115, 0.117]$.
- **Weak-tie bridging in segregated SBM ($h=0.85$, signals seeded in Block 0):**  
  - When inter-block bridges are weak ($R = 0.15$) and forwarding favors strong ties ($\theta_R = +0.6$), Block-1 exposure drops to `0.514` (vs. `0.790` at $\theta_R=0$) and `community_belief_gap` widens to `0.578` (at $\beta_{R,\text{ep}}=0$) / `0.581` (at $\beta_{R,\text{ep}}=2$).
  - When bridges are weak ($R = 0.15$) and forwarding favors weak ties ($\theta_R = -0.6$), Block-1 exposure rises to `0.804` and `community_belief_gap` narrows to `0.495` (`0.502` at $\beta_{R,\text{ep}}=2$), matching strong bridges ($R=0.85, \theta_R=+0.6$: exposure `0.791`, gap `0.496` / `0.484`).

#### Experiment 4: Information Accuracy vs. Trust and Social Conformity (`exp4_info_vs_social.csv`)
Starting from $\bar{b}_0 = \bar{e}_0 = 0.75$ with $v_{\text{true}} = 0.15$ ($\varepsilon = 0.50, c = 1.5$):
- **Effect of social conformity ($\lambda_{\text{soc}}$):** At $a_{\text{info}}=0.90, \omega_T=0$, $\lambda_{\text{soc}}=0.0$ drives $\bar{b}_T = 0.338$ $[0.335, 0.340]$ (`shift = 0.409`), whereas $\lambda_{\text{soc}}=0.6$ pins $\bar{b}_T = 0.577$ $[0.575, 0.578]$ (`shift = 0.171`).
- **Effect of trust-gating ($\omega_T = 1.0$):** At $a_{\text{info}}=0.90, \lambda_{\text{soc}}=0.6$, low trust ($\mu_T = 0.15$) blocks truth convergence ($\bar{b}_T = 0.687$ $[0.683, 0.692]$, `shift = 0.090`), compared to high trust ($\mu_T = 0.85$: $\bar{b}_T = 0.568$ $[0.566, 0.571]$, `shift = 0.179`). Even at $\lambda_{\text{soc}}=0.0$, low trust with high accuracy ($\bar{b}_T = 0.432$) trails high trust with *low* accuracy ($\bar{b}_T = 0.375$).
- **Effect of accuracy ($a_{\text{info}}$):** Raising $a_{\text{info}}$ from $0.15 \to 0.90$ shifts $\bar{b}_T$ by only $0.022$–$0.043$ on average because signal noise is zero-mean.

#### Experiment 7: $2^4$ Factorial Interactions (`exp7_factorial_interactions.csv`)
In both `persistence_combined` and `emergence_polarized`, main effects and two-way interactions of $(\beta_T, \beta_X, \beta_A, \beta_R) \in \{0, 1.5\}^4$ are **statistically detectable on large cell samples for $\beta_T, \beta_X$ yet tiny in practical magnitude**:
- `persistence_combined`, `mean_falsification_gap`: $\beta_T = -0.00712$ ($p < 10^{-4}$), $\beta_X = -0.00393$ ($p < 10^{-4}$), $\beta_T \times \beta_X = +0.00138$ ($p = 0.079$, non-significant); all other effects $|\text{eff}| \le 0.0001$. On `hidden_dissent_fraction`: $\beta_X = -0.01365$, $\beta_T = -0.01323$, $\beta_T \times \beta_X = -0.00615$ ($p = 0.0001$).
- `emergence_polarized`, `mean_falsification_gap`: largest term $\beta_X \times \beta_A = +0.00401$ ($p = 0.257$, non-significant). On `mean_public_expression`: $\beta_X = +0.03750$ ($p = 0.040$); all two-way interactions non-significant ($p \ge 0.19$).

#### Experiment 8: Nonlinearity, Hysteresis, Robustness, and Thresholds
1. **$\gamma$ sweep (`exp8_gamma_nonlinearity.csv`, `combined` $c=2.5$):** Under Hill, $\gamma=1.0 \implies G_T = 0.014, H_T = 0.000$; $\gamma=1.5 \implies 0.097, 0.000$; $\gamma=2.0 \implies 0.103, 0.000$; $\gamma=3.0 \implies 0.525, 0.998$; $\gamma=4.0 \implies 0.546, 0.999$; $\gamma=8.0 \implies 0.552, 0.999$. Under Logistic ($\kappa_\gamma = 2\gamma$), $\gamma=4.0$ yields $G_T = 0.099, H_T = 0.000$ (collapsing!), and requires $\gamma=8.0$ ($\kappa_\gamma = 16$) to reach $G_T = 0.540, H_T = 1.000$.
2. **Hysteresis area (`exp8_hysteresis.csv`, `conformity_dissent` $c \in [0, 4]$):** Hill areas: `0.0000` ($\gamma=1.0$), `0.2738` ($\gamma=1.5$), `1.1545` ($\gamma=2.0$), `1.8612` ($\gamma=3.0$), `1.9883` ($\gamma=4.0$), `2.4492` ($\gamma=6.0$), `2.4520` ($\gamma=8.0$). Logistic areas: `0.0020` ($\gamma=1.0$), `1.1255` ($\gamma=4.0$), `1.9429` ($\gamma=8.0$).
3. **Topology $\times N$ (`exp8_robustness_grid.csv`):** Across ER, WS, BA, SBM and $N \in \{40, 80, 160\}$, `persistence_combined` yields $G_T \in [0.531, 0.549]$ and $H_T \in [0.967, 1.000]$.
4. **Functional ablations:** `influence_aggregation` (`exponential` vs. `additive`) gives identical $G_T$ (`0.535` vs. `0.535` in persistence; `0.115` vs. `0.115` in emergence). `belief_update_mode` (`weighted_logit_pooling` vs. `convex_fj`) lowers $\bar{b}_T$ slightly (`0.193` vs. `0.229` in persistence; `0.113` vs. `0.161` in emergence).
5. **Threshold sensitivity (`exp8_threshold_sensitivity.csv`):** At $\tau \in \{0.35, 0.50, 0.65\}$: `conformity_dissent` shifts $0.595 \to 0.810 \to 0.974$; `combined_uniform` shifts $0.863 \to 0.999 \to 1.000$; `emergence_polarized` shifts $0.074 \to 0.000 \to 0.000$; `institutional_shock` stays $0.003 \to 0.000 \to 0.000$.

---

### 8–12. Synthesis: Robustness, Fragility, Negligible Effects, Alternatives, and Empirical Needs

- **Robust results (question 8):** (a) Pre-existing hidden dissent persists robustly across topologies and $N \in \{40, 80, 160\}$ when $c$ and $g'(0.5)$ are high; (b) reducing $c$ collapses compliance; (c) social conformity and low trust strongly inhibit truth-tracking even when signals are accurate; (d) weak bridges limit inter-community diffusion when $\theta_R > 0$; (e) widespread opposite-side hidden dissent does not emerge from aligned initial states under localized truth signals.
- **Arbitrary / fragile results (question 9):** Exact tipping thresholds $c^*$ and $\gamma^*$ depend on Hill vs. Logistic functional steepness; `hidden_dissent_fraction` depends on $\tau$ when beliefs sit near $0.35$–$0.65$; exposure depends strongly on `random` vs. `fixed` seeding.
- **Negligible effects (question 10):** Pure softmax weight heterogeneity ($\beta_A, \beta_X, \beta_T, \beta_R, \beta_C$) without trust-gating or bridge bottlenecks; age-effect functional form at the macro mean level; `exponential` vs. `additive` potential form; mid-run rewiring or credibility halving under locked-in conformity ($c=3.0$).
- **Alternative explanations (question 11) & empirical comparison requirements (question 12):** See `docs/limitations.md` and `docs/empirical_relevance.md`.
