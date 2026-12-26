# Experimental Results and Scientific Interpretation

This report summarizes the controlled experimental programme stored in `results/data/*.csv` and plotted in `results/figures/*.png`:
- **100 matched random seeds** (`100..199`) for Family A (Emergence), Family B (Persistence), Family C (Transitions), Experiments 2, 3, 4, 7 (across 4 network configurations), and Experiment 8 (slope-matched Hill vs. logistic nonlinearity, hysteresis, topology/size/functional robustness, and threshold sensitivity).
- **200 matched random seeds** (`100..299`) for Experiment 1 (equal vs. heterogeneous influence) to establish with high precision whether small macro differences are genuinely negligible in practical magnitude.

Every reported mean, standard deviation, 95% $t$-confidence interval, paired difference, effect size (paired Cohen's $d_z$ and pooled Cohen's $d$), and quantile distribution comes directly from the saved CSV files.

*(Historical note: v1 outputs from commit `3bea4b4` are archived in `results/legacy_v1/` and are not comparable to v2 because v1 initialized `conformity_dissent` and `combined` with pre-existing divergence without testing aligned emergence, used single-scalar `signal_quality`, lacked directed dyadic trust and relationship strength, and did not slope-match alternative conformity functions.)*

---

## Executive Summary

- **Most important finding:**  
  Widespread hidden dissent (a skeptical private majority publicly endorsing the opposite stance) **persists strongly** once established (`hidden_dissent_fraction` $H_T = 1.000$, `mean_falsification_gap` $G_T = 0.546$), **collapses only when dissent costs fall** ($G_T: 0.551 \to 0.095$), and **rarely emerges spontaneously from aligned initial states** ($e_i(0) = b_i(0)$) when localized counter-evidence is active ($H_T \le 0.056$ across all localized-evidence cells; $0.000$ in skewed beliefs). Separately, **social conformity ($\lambda_{\text{soc}}$) and trust-gated signal acceptance ($\omega_T, \mu_T$) increase belief estimation error (`belief_mae`, `belief_rmse`) far more than low objective signal accuracy ($a_{\text{info}}$)**, while **weak inter-community bridges impede cross-group learning when forwarding favors strong ties ($\theta_R > 0$)**.

- **Strongest mechanisms:**  
  **Conformity cost ($c$) paired with midpoint norm-salience slope ($\gamma = g'(0.5)$)** dominates public expression and falsification: cutting $c \times 0.25$ at $T_{\text{shock}} = 30$ is the *only* transition shock that collapses false consensus ($v_{\max} = 0.235$, $H_T \to 0.000$). For private belief accuracy (Exp 4, 100 matched seeds), **social conformity ($\lambda_{\text{soc}} = 0.6$ vs. $0.0$)** raises `belief_mae` by $\approx +0.239$ and **low trust ($\mu_T = 0.15$ vs. $0.85$ at $\omega_T = 1.0, a_{\text{info}} = 0.90$)** raises `belief_mae` by $+0.0986$ ($\lambda_{\text{soc}}=0$) to $+0.1179$ ($\lambda_{\text{soc}}=0.6$), compared to $+0.0247$–$+0.0384$ for low objective accuracy ($a_{\text{info}} = 0.15$ vs. $0.90$).

- **Slope-matched Hill vs. logistic conformity (corrected comparison):**  
  When the boundary-normalised logistic curve is **mathematically slope-matched** to the Hill curve at $m = 0.5$ via $\kappa^*(\gamma)$ solving $(\kappa^*/4)/\tanh(\kappa^*/4) = \gamma$, **hysteresis, persistence, and collective dissent-cost transitions are robust across both functional forms**. At $\gamma = 4.0, c = 2.5$, Hill and slope-matched logistic yield $G_T = 0.546$ vs. $0.541$ (matched difference $-0.0051$, 95% CI $[-0.0054, -0.0048]$, $H_T = 1.000$ in both), hysteresis areas of $2.0266$ vs. $1.9792$, and `institutional_shock` collapse velocities of $0.235$ vs. $0.234$. An earlier uncontrolled comparison ($\kappa = 2\gamma$) had half the midpoint slope and wrongly attributed a slope mismatch to the logistic form.

- **Negligible macro effects confirmed at 100–200 matched seeds:**  
  Pure softmax influence-weight heterogeneity ($\beta_A, \beta_X, \beta_T, \beta_R, \beta_C$) strongly concentrates *who* holds dyadic influence (outgoing epistemic Gini rises from $0.093$ to $0.249$, $+0.1567$, $d = +10.61$), yet shifts population-level $G_T$ by less than $0.009$ in `persistence_combined` (200 matched seeds: $-0.0082$, SD $0.0054$, 95% CI $[-0.0090, -0.0075]$) and less than $0.003$ in `emergence_skewed` ($+0.0014$, SD $0.0034$). Across **all four network configurations** in Exp 7 (Watts–Strogatz, Barabási–Albert, homophilic SBM persistence, and polarized SBM emergence; 100 seeds each), `beta_A` and `beta_R` main effects and all two-way interactions involving them are statistically indistinguishable from zero ($|\text{eff}| \le 0.0024$).

---

## 1. Family A: Emergence from Aligned Initial States ($e_i(0) = b_i(0)$, Exp 5)

At $t = 0$, $G_0 = 0.0000$ in every run ($N = 80$, 100 matched seeds `100..199`, `exp5_emergence.csv`):

| Belief Distribution | Counter-Evidence | Influence Regime | $c$ | $\bar{b}_T$ | $\bar{e}_T$ | $G_T$ [95% CI] | SD ($G_T$) | 5th–95th ($G_T$) | $H_T$ ($\tau=0.50$) | Bipolarity | $\mathrm{MAE}_T$ |
|---|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|
| `symmetric` ($\mu=0.50$) | `localized` ($\eta=0.20$) | `equal` | 0.0 | 0.278 | 0.278 | 0.000 [0.000, 0.000] | 0.000 | [0.000, 0.000] | 0.000 | 0.000 | 0.128 |
| `symmetric` ($\mu=0.50$) | `localized` ($\eta=0.20$) | `equal` | 2.5 | 0.207 | 0.077 | 0.152 [0.145, 0.159] | 0.036 | [0.136, 0.156] | 0.011 | 0.002 | 0.069 |
| `symmetric` ($\mu=0.50$) | `localized` ($\eta=0.20$) | `heterogeneous` | 2.5 | 0.218 | 0.094 | 0.161 [0.152, 0.170] | 0.046 | [0.141, 0.264] | 0.025 | 0.007 | 0.080 |
| `symmetric` ($\mu=0.50$) | `localized` ($\eta=0.20$) | `heterogeneous` | 4.0 | 0.221 | 0.125 | 0.196 [0.180, 0.212] | 0.079 | [0.153, 0.391] | 0.056 | 0.018 | 0.086 |
| `symmetric` ($\mu=0.50$) | `none` ($\eta=0.0$) | `equal` | 2.5 | 0.480 | 0.458 | 0.227 [0.224, 0.230] | 0.016 | [0.199, 0.253] | 0.160 | 0.244 | —* |
| `symmetric` ($\mu=0.50$) | `none` ($\eta=0.0$) | `equal` | 4.0 | 0.484 | 0.460 | 0.269 [0.265, 0.273] | 0.021 | [0.239, 0.302] | 0.231 | 0.284 | —* |
| `symmetric` ($\mu=0.50$) | `none` ($\eta=0.0$) | `heterogeneous` | 2.5 | 0.469 | 0.428 | 0.229 [0.226, 0.232] | 0.016 | [0.203, 0.252] | 0.159 | 0.259 | —* |
| `skewed` ($\mu=0.35$) | `localized` | `equal` | 2.5 | 0.162 | 0.046 | 0.116 [0.115, 0.117] | 0.004 | [0.109, 0.123] | 0.000 | 0.000 | 0.031 |
| `skewed` ($\mu=0.35$) | `none` | `equal` | 4.0 | 0.197 | 0.040 | 0.158 [0.155, 0.161] | 0.013 | [0.134, 0.180] | 0.088 | 0.067 | —* |
| `polarized` (0.25 vs 0.75) | `localized` | `equal` | 2.5 | 0.294 | 0.374 | 0.207 [0.202, 0.213] | 0.027 | [0.145, 0.229] | 0.004 | 0.084 | 0.161 |
| `polarized` (0.25 vs 0.75) | `none` | `equal` | 2.5 | 0.500 | 0.501 | 0.093 [0.092, 0.095] | 0.007 | [0.085, 0.105] | 0.006 | 0.545 | —* |

*\*In zero-evidence (`none`) runs, `true_state` never enters the dynamics; beliefs represent subjective attitudes rather than estimates of an objective state, so MAE against `true_state` is omitted as an estimation-error metric.*

**Interpretation:** Under localized evidence around $v_{\text{true}} = 0.15$, public expressions follow private skepticism downward, producing same-side overshooting ($G_T \approx 0.116$–$0.260$) with minimal opposite-side hidden dissent ($H_T = 0.000$ in skewed beliefs, $0.004$–$0.008$ in polarized beliefs, and $0.011$–$0.056$ in symmetric beliefs with an occasional upper-tail seed at $c=4.0$). Moderate opposing-side dissent ($H_T = 0.160$–$0.231$) appears only when initial beliefs are symmetric around $0.50$ with **no** external evidence.

---

## 2. Family B: Persistence of Pre-Existing Divergence (`scenarios_persistence.csv`, 100 seeds)

- `info_only` ($c=0$, WS, equal): $\bar{b}_T = \bar{e}_T = 0.400$, $G_T = 0.000$, $H_T = 0.000$, $\mathrm{MAE}_T = 0.200$, $\mathrm{RMSE}_T = 0.205$ (heterogeneous: $\bar{b}_T = 0.423$, $\mathrm{MAE}_T = 0.223$, $\mathrm{RMSE}_T = 0.229$).
- `social_influence` ($c=0$, WS, equal; subjective-attitude regime, zero signals): $\bar{b}_T = \bar{e}_T = 0.495$, $G_T = 0.000$, `public_expression_concentration` $= 0.978$ (tight concentration around neutral $0.50$, not directional consensus).
- `conformity_dissent` (subjective-attitude regime, zero signals): equal and heterogeneous yield identical $\bar{b}_T = 0.340, \bar{e}_T = 0.834, G_T = 0.494$ $[0.492, 0.496], H_T = 0.814$ on WS ($G_T = 0.493, H_T = 0.820$ on BA; $G_T = 0.492, H_T = 0.811$ on SBM).
- `combined` (WS): `equal` gives $\bar{b}_T = 0.228, \bar{e}_T = 0.774, G_T = 0.546$ $[0.545, 0.548], H_T = 1.000, \mathrm{MAE}_T = 0.081, \mathrm{RMSE}_T = 0.119$; `heterogeneous` gives $\bar{b}_T = 0.239, \bar{e}_T = 0.778, G_T = 0.538$ $[0.537, 0.540], H_T = 0.981, \mathrm{MAE}_T = 0.093, \mathrm{RMSE}_T = 0.135$ (virtually identical on BA and SBM).

---

## 3. Family C: Mid-Run Transitions at $T_{\text{shock}} = 30$ (Exp 6, 100 seeds)

| Condition (`equal` unless noted) | Step 80 $\bar{b}_T$ | Step 80 $\bar{e}_T$ | $G_T$ [95% CI] | $H_T$ | $v_{\max}$ | Community Gap |
|---|---:|---:|---|---:|---:|---:|
| `no_shock` | 0.263 | 0.814 | 0.551 [0.549, 0.553] | 0.986 | 0.026 | 0.015 |
| `dissent_cost` ($c \times 0.25$) | 0.222 | **0.127** | **0.095** [0.094, 0.096] | **0.000** | **0.235** | 0.011 |
| `dissent_cost` (`heterogeneous`) | 0.225 | **0.129** | **0.096** [0.095, 0.097] | **0.000** | **0.232** | 0.011 |
| `info_access` ($\eta: 0.05 \to 0.40$) | 0.244 | 0.809 | 0.564 [0.564, 0.565] | 1.000 | 0.026 | 0.008 |
| `network_rewire` (30% observable) | 0.257 | 0.812 | 0.555 [0.553, 0.557] | 0.994 | 0.026 | 0.012 |
| `credibility_shift` ($\kappa_0 \times 0.5$) | 0.265 | 0.814 | 0.549 [0.548, 0.551] | 0.993 | 0.029 | 0.012 |
| `influence_redistribution` (`het.`) | 0.252 | 0.811 | 0.559 [0.558, 0.560] | 0.998 | 0.027 | 0.011 |
| `community_bridge_control` (SBM) | 0.361 | 0.814 | 0.453 [0.452, 0.455] | 0.669 | 0.014 | 0.279 |
| `community_bridge` (+12 bridges, SBM) | 0.360 | 0.814 | 0.454 [0.453, 0.455] | 0.676 | 0.014 | 0.278 |

Only cutting `dissent_cost` breaks the false consensus. Observable rewiring, an eightfold information surge, credibility halving, community bridging, and influence redistribution leave $\bar{e}_T \ge 0.809$ because agents cannot observe neighbors' private skepticism.

---

## 4. Experiment 1: Equal vs. Heterogeneous Influence (200 Matched Seeds)

Paired differences (`heterogeneous - uniform`, $n = 200$ matched seeds `100..299`, `exp1_equal_vs_heterogeneous.csv`):

| Context & Seeding | Metric | Uniform | Heterog. | Mean Diff | SD (Diff) | 95% CI | Cohen's $d_z$ ($d$) | Median [IQR] | 5th–95th |
|---|---|---:|---:|---:|---:|---|---:|---|---|
| `persistence_combined` (`random`) | `mean_falsification_gap` | 0.5459 | 0.5377 | $-0.0082$ | 0.0054 | $[-0.0090, -0.0075]$ | $-1.51$ ($-1.04$) | $-0.0083$ [0.0074] | $[-0.0188, -0.0008]$ |
| `persistence_combined` (`random`) | `hidden_dissent_fraction` | 0.9994 | 0.9813 | $-0.0181$ | 0.0158 | $[-0.0203, -0.0159]$ | $-1.14$ ($-1.58$) | $-0.0125$ [0.0125] | $[-0.0500, +0.0000]$ |
| `persistence_combined` (`random`) | `belief_mae` | 0.0813 | 0.0936 | $+0.0123$ | 0.0070 | $[+0.0113, +0.0133]$ | $+1.77$ ($+1.11$) | $+0.0124$ [0.0091] | $[+0.0023, +0.0256]$ |
| `persistence_combined` (`random`) | `influence_gini_ep` | 0.093 | 0.249 | $+0.1567$ | 0.0194 | $[+0.1540, +0.1594]$ | $+8.09$ ($+10.61$) | $+0.1575$ [0.0274] | $[+0.1263, +0.1895]$ |
| `persistence_combined` (`fixed`) | `mean_falsification_gap` | 0.4556 | 0.4537 | $-0.0019$ | 0.0096 | $[-0.0033, -0.0006]$ | $-0.20$ ($-0.12$) | $-0.0022$ [0.0107] | $[-0.0173, +0.0145]$ |
| `persistence_combined` (`fixed`) | `hidden_dissent_fraction` | 0.7591 | 0.7589 | $-0.0001$ | 0.0083 | $[-0.0013, +0.0010]$ | $-0.02$ ($0.00$) | $0.0000$ [0.0000] | $[-0.0125, +0.0125]$ |
| `emergence_skewed` (`random`) | `mean_falsification_gap` | 0.1165 | 0.1178 | $+0.0014$ | 0.0034 | $[+0.0009, +0.0018]$ | $+0.40$ ($+0.33$) | $+0.0015$ [0.0041] | $[-0.0040, +0.0070]$ |
| `emergence_skewed` (`fixed`) | `mean_falsification_gap` | 0.1348 | 0.1372 | $+0.0024$ | 0.0044 | $[+0.0018, +0.0030]$ | $+0.55$ ($+0.24$) | $+0.0024$ [0.0055] | $[-0.0048, +0.0098]$ |

**Interpretation:** Although 200 matched seeds resolve small differences with high statistical precision (small $p$-values because matched-seed variance is tiny), **the practical macro magnitude is small** ($\lvert \Delta G_T \rvert \le 0.0082$, $\lvert \Delta H_T \rvert \le 0.0181$) and arises almost entirely from the epistemic channel (`epistemic_only` matches `heterogeneous` to 4 decimal places, while `normative_only` matches `uniform`) because `credibility_experience_weight=0.5` and `info_trust_weight=0.5` lower mean relay packet weight slightly below $\kappa_0 = 0.85$. Structurally, however, heterogeneous weights transform *who* leads (epistemic Gini $+0.1567$, normative Gini $+0.0904$).

---

## 5. Experiment 2: Synthetic `age_percentile` vs. `topic_experience_score` (100 Seeds)

- **Dyadic influence (`exp2_age_vs_expertise.csv`, $\beta_A = \beta_X = 2.0, \rho_{AX} = 0.0$):**
  - `age_effect_mode="zero"`: low-`age_percentile`/high-`topic_experience_score` agents hold `1.555` vs. `0.516` (`0.0%` dominance by high-age/low-experience; $r_X = +0.920, r_A = -0.001$).
  - `age_effect_mode="negative"`: `2.250` vs. `0.268` (`0.0%` dominance).
  - `age_effect_mode="inverted_u"`: `1.243` vs. `0.404` (`0.0%` dominance).
  - `age_effect_mode="positive"`: `0.876` vs. `0.850` (`45.0%` dominance); when $\beta_A = 2.0, \beta_X = 0.0$ (`positive`), high-`age_percentile`/low-experience agents dominate `100.0%` of seeds (`1.550` vs. `0.527`, $r_A = +0.914$).
- **Collinearity ($\rho_{AX}$):** With $\beta_A = 0.0$ (`zero`) and $\beta_X = 2.0$, setting $\rho_{AX} = +0.7$ induces a spurious correlation $r_A = +0.615$ between `age_percentile` and epistemic influence ($r_A = -0.617$ at $\rho_{AX} = -0.7$).
- **Macro stability:** Across all 18 cells, `mean_belief_shift` stays in `[0.0903, 0.0962]` and $G_T$ in `[0.5418, 0.5463]`.

---

## 6. Experiment 3: Mechanism Isolation & Weak-Tie Bridging (100 Seeds)

- **Single-mechanism isolation (`persistence_combined`):** `uniform` ($G_T=0.5462$, $\mathrm{MAE}=0.0808$), `beta_C_only` ($0.5463, 0.0808$), `beta_R_only` ($0.5462, 0.0809$), `beta_X_only` ($0.5419, 0.0870$), `beta_T_only` ($0.5406, 0.0892$), `all_combined` ($0.5384, 0.0926$).
- **Weak-tie bridging in segregated SBM ($h = 0.85$, signals seeded in Block 0):**
  - With weak inter-block bridges ($R = 0.15, \beta_{R,\text{ep}} = 0$), switching forwarding from strong-tie advantage ($\theta_R = +0.6$) to weak-tie advantage ($\theta_R = -0.6$) increases Block-1 exposure from `0.507` $[0.452, 0.562]$ to `0.773` $[0.725, 0.820]$ (matched paired difference $+0.2655$, SD $0.2936$, 95% CI $[+0.2072, +0.3238]$, $d_z = +0.90, d = +1.02$) and narrows `community_belief_gap` from `0.594` $[0.581, 0.608]$ to `0.512` $[0.498, 0.526]$ (matched difference $-0.0821$, SD $0.0527$, 95% CI $[-0.0926, -0.0716]$, $d_z = -1.56, d = -1.20$).

---

## 7. Experiment 4: Information Accuracy vs. Trust & Social Conformity (100 Matched Seeds)

Starting from $\bar{b}_0 = \bar{e}_0 = 0.75$ with active objective reference $v_{\text{true}} = 0.15$ ($\varepsilon = 0.50, c = 1.5$, `exp4_info_vs_social.csv`), estimation accuracy is measured by `belief_mae` and `belief_rmse`:

| $\lambda_{\text{soc}}$ | $\omega_T$ | $\mu_T$ | $a_{\text{info}}$ | $\bar{b}_T$ | $\mathrm{MAE}_T$ [95% CI] | $\mathrm{RMSE}_T$ [95% CI] |
|---:|---:|---:|---:|---:|---|---|
| 0.0 | 0 | 0.85 | 0.90 | 0.339 | 0.189 [0.188, 0.190] | 0.192 [0.191, 0.193] |
| 0.0 | 0 | 0.85 | 0.15 | 0.377 | 0.227 [0.223, 0.232] | 0.231 [0.227, 0.235] |
| 0.0 | 1 | 0.85 | 0.90 | 0.333 | 0.183 [0.182, 0.184] | 0.186 [0.185, 0.187] |
| 0.0 | 1 | 0.15 | 0.90 | 0.432 | 0.282 [0.280, 0.283] | 0.290 [0.288, 0.292] |
| 0.6 | 0 | 0.85 | 0.90 | 0.578 | 0.428 [0.427, 0.429] | 0.428 [0.427, 0.429] |
| 0.6 | 1 | 0.85 | 0.90 | 0.568 | 0.418 [0.418, 0.419] | 0.419 [0.418, 0.420] |
| 0.6 | 1 | 0.15 | 0.90 | 0.686 | 0.536 [0.534, 0.538] | 0.539 [0.537, 0.541] |
| 0.6 | 1 | 0.15 | 0.15 | 0.703 | 0.553 [0.551, 0.556] | 0.556 [0.554, 0.559] |

**Matched-seed paired differences ($n = 100$):**
- **Low vs. high trust ($\mu_T = 0.15$ vs. $0.85$ at $\omega_T = 1, a_{\text{info}} = 0.90$):** $\Delta \mathrm{MAE} = +0.0986$ (SD $0.0090$, 95% CI $[+0.0968, +0.1004]$, $d_z = +10.98$) at $\lambda_{\text{soc}} = 0.0$, and $+0.1179$ (SD $0.0096$, 95% CI $[+0.1160, +0.1198]$, $d_z = +12.28$) at $\lambda_{\text{soc}} = 0.6$ ($\Delta \mathrm{RMSE} = +0.1044$ and $+0.1202$).
- **Low vs. high accuracy ($a_{\text{info}} = 0.15$ vs. $0.90$ at $\omega_T = 0$):** $\Delta \mathrm{MAE} = +0.0384$ (SD $0.0174$, 95% CI $[+0.0350, +0.0419]$, $d_z = +2.21$) at $\lambda_{\text{soc}} = 0.0$, and $+0.0247$ (SD $0.0118$, 95% CI $[+0.0224, +0.0271]$, $d_z = +2.09$) at $\lambda_{\text{soc}} = 0.6$.

---

## 8. Experiment 7: $2^4$ Factorial Interactions Across Four Network Configurations (100 Seeds Each)

To test whether `age_percentile` ($\beta_A$), `topic_experience_score` ($\beta_X$), directed trust ($\beta_T$), and relationship strength ($\beta_R$) have independent or interaction effects under different network structures, Experiment 7 crosses $(\beta_T, \beta_X, \beta_A, \beta_R) \in \{0.0, 1.5\}^4$ across four network contexts ($100 \times 16 = 1{,}600$ runs per context, `exp7_factorial_interactions.csv`):

| Network Context | $\beta_T$ Effect [95% CI] | $\beta_X$ Effect [95% CI] | $\beta_A$ Effect ($p$) | $\beta_R$ Effect ($p$) | Largest 2-Way Interaction ($p$) |
|---|---|---|---|---|---|
| `persistence_combined_ws` | $-0.00468$ $[-0.00542, -0.00393]$ | $-0.00331$ $[-0.00406, -0.00256]$ | $+0.00004$ ($0.907$) | $-0.00001$ ($0.989$) | $\beta_T \times \beta_X = +0.00101$ ($0.008$) |
| `persistence_combined_ba` | $-0.00508$ $[-0.00582, -0.00434]$ | $-0.00292$ $[-0.00366, -0.00219]$ | $-0.00003$ ($0.928$) | $-0.00001$ ($0.976$) | $\beta_T \times \beta_X = +0.00041$ ($0.272$) |
| `persistence_combined_sbm` | $-0.00451$ $[-0.00525, -0.00376]$ | $-0.00286$ $[-0.00360, -0.00211]$ | $-0.00003$ ($0.929$) | $-0.00002$ ($0.948$) | $\beta_T \times \beta_X = +0.00047$ ($0.220$) |
| `emergence_polarized_sbm` | $-0.00445$ $[-0.00704, -0.00187]$ | $-0.00143$ $[-0.00401, +0.00116]$ | $-0.00000$ ($0.997$) | $-0.00011$ ($0.935$) | $\beta_X \times \beta_A = +0.00238$ ($0.071$) |

**Conclusion:** Across Watts–Strogatz, Barabási–Albert, and homophilic SBM networks, `age_percentile` and `relationship_strength` softmax weights produce **genuinely negligible** independent or interaction effects on population-level falsification. Only $\beta_T$ and $\beta_X$ produce tiny, consistent shifts ($\approx -0.003$ to $-0.005$) driven by their paired signal-acceptance weights ($\omega_T = 0.5, \phi_X = 0.5$).

---

## 9. Experiment 8: Slope-Matched Conformity Comparison, Hysteresis, Robustness & Thresholds (100 Seeds)

### 9.1 Slope-Matched Hill vs. Logistic Conformity (`exp8_gamma_nonlinearity.csv`, `exp8_hysteresis.csv`)

Both `"hill"` and `"logistic"` are matched to identical midpoint slope $g'(0.5) = \gamma$, boundary values $g(0)=0, g(1)=1$, odd symmetry, and linear limit $g_1(m) = m$ via $\kappa^*(\gamma)$ solving $(\kappa^*/4)/\tanh(\kappa^*/4) = \gamma$:

| Matched Slope $\gamma = g'(0.5)$ | $\kappa^*(\gamma)$ | Hill $G_T$ ($c=2.5$) | Logistic $G_T$ ($c=2.5$) | Matched Diff [95% CI] | Hill $\Delta_{\text{hyst}}$ | Logistic $\Delta_{\text{hyst}}$ |
|---:|---:|---:|---:|---|---:|---:|
| 1.0 | 0 (linear) | 0.014 | 0.014 | $+0.0000$ $[0.0000, 0.0000]$ | 0.0001 | 0.0001 |
| 1.5 | 5.5380 | 0.097 | 0.089 | $-0.0088$ $[-0.0088, -0.0087]$ | 0.2106 | 0.0904 |
| 2.0 | 7.6601 | 0.103 | 0.099 | $-0.0040$ $[-0.0040, -0.0040]$ | 1.1544 | 1.0792 |
| 3.0 | 11.9389 | 0.526 | 0.514 | $-0.0119$ $[-0.0121, -0.0117]$ | 1.8599 | 1.8363 |
| 4.0 | 15.9893 | 0.546 | 0.541 | $-0.0051$ $[-0.0054, -0.0048]$ | 2.0266 | 1.9792 |
| 6.0 | 23.9997 | 0.553 | 0.552 | $-0.0007$ $[-0.0008, -0.0006]$ | 2.4434 | 2.4416 |
| 8.0 | 32.0000 | 0.553 | 0.553 | $-0.0001$ $[-0.0001, -0.0001]$ | 2.4519 | 2.4515 |

- **Collective transitions (`institutional_shock`, `exp8_robustness_grid.csv`, 100 matched seeds):** Hill yields $\bar{e}_T = 0.127, G_T = 0.095, H_T = 0.000, v_{\max} = 0.235$; slope-matched logistic yields $\bar{e}_T = 0.128, G_T = 0.094, H_T = 0.000, v_{\max} = 0.234$ (matched paired difference $-0.0007$ on $G_T$ and $-0.0014$ on $v_{\max}$).
- **Takeaway:** Hysteresis, persistent false consensus, and collective transitions are **robust across Hill and slope-matched logistic conformity curves**; only near the bifurcation onset ($\gamma = 1.5$) does tail curvature create a modest difference in hysteresis area ($0.2106$ vs. $0.0904$). What governs bistability is the **midpoint slope $\gamma$** relative to $(1+c)/c$, not the algebraic Hill formula.

### 9.2 Structural, Functional-Form, and Threshold Robustness (`exp8_robustness_grid.csv`, `exp8_threshold_sensitivity.csv`)

- **Topology $\times$ Population Size $N$:** Across ER, WS, BA, and SBM and $N \in \{40, 80, 160\}$, `persistence_combined` yields $G_T \in [0.534, 0.546]$ and $H_T \in [0.974, 1.000]$.
- **Potential aggregation (`exponential` vs. `additive`):** Identical to 3 decimal places in both `persistence_combined` ($G_T = 0.538$ vs. $0.538$, $\mathrm{MAE} = 0.093$ vs. $0.093$) and `emergence_skewed` ($G_T = 0.117$ vs. $0.117$).
- **Belief pooling (`convex_fj` vs. `weighted_logit_pooling`):** `weighted_logit_pooling` pulls beliefs closer to $v_{\text{true}} = 0.15$ in `persistence_combined` ($\bar{b}_T = 0.192$ vs. $0.228$, $\mathrm{MAE}_T = 0.046$ vs. $0.081$) while leaving the persistence regime intact ($G_T = 0.571$ vs. $0.546$).
- **Threshold sensitivity ($\tau \in \{0.35, 0.50, 0.65\}$):** `conformity_dissent` shifts $0.604 \to 0.814 \to 0.978$; `combined_uniform` shifts $0.866 \to 1.000 \to 1.000$; `emergence_polarized` shifts $0.068 \to 0.004 \to 0.000$; `institutional_shock` stays $0.003 \to 0.000 \to 0.000$.

---

## 10. Experiment 9: Decoupled $2^4$ Factorial Over Softmax Weights vs. Signal Gating (100 Matched Seeds)

Because Experiment 7 coupled dyadic trust/experience softmax weights ($\beta_T, \beta_X$) with signal-acceptance and credibility-gating weights ($\omega_T = 0.5$ whenever $\beta_T > 0$; $\phi_X = 0.5$ whenever $\beta_X > 0$), Experiment 7 alone could not separate whether its small main effects on $G_T$ ($\approx -0.0047$ and $-0.0033$) were caused by dyadic softmax neighbor reweighting or by signal gating. Experiment 9 (`experiments/decoupled_trust_experience.py`, `results/data/exp9_decoupled_trust_experience.csv`, `results/figures/fig11_exp9_decoupled_trust_experience.png`) resolves this confound with an orthogonal $2^4$ design crossing $\beta_T^{\mathrm{ep}} \in \{0.0, 1.5\}$, $\beta_X^{\mathrm{ep}} \in \{0.0, 1.5\}$, $\omega_T \in \{0.0, 0.5\}$, and $\phi_X \in \{0.0, 0.5\}$ on the `combined` Watts–Strogatz persistence baseline ($16 \times 100 = 1{,}600$ runs, matched seeds `100..199`; all other $\beta = 0$):

| Factor / Two-Way Interaction | $G_T$ Effect [95% CI] ($p$) | $\mathrm{MAE}_T$ Effect [95% CI] ($p$) | $H_T$ Effect ($p$) | Epistemic Gini Effect ($p$) |
|---|---|---|---|---|
| $\beta_T^{\mathrm{ep}}$ (dyadic softmax) | $-0.00001$ $[-0.00075, +0.00074]$ ($0.990$) | $+0.00001$ $[-0.00103, +0.00105]$ ($0.989$) | $-0.00005$ ($0.928$) | **$+0.01168$** ($7.3\times 10^{-67}$) |
| $\beta_X^{\mathrm{ep}}$ (dyadic softmax) | $-0.00002$ $[-0.00076, +0.00073]$ ($0.962$) | $+0.00003$ $[-0.00102, +0.00107]$ ($0.961$) | $+0.00005$ ($0.928$) | **$+0.12787$** ($<10^{-300}$) |
| $\omega_T$ (`info_trust_weight`) | **$-0.00467$** $[-0.00541, -0.00392]$ ($2.9\times 10^{-33}$) | **$+0.00703$** $[+0.00599, +0.00807]$ ($4.1\times 10^{-38}$) | **$-0.00933$** ($1.2\times 10^{-66}$) | $0.00000$ ($1.000$) |
| $\phi_X$ (`credibility_experience_weight`) | **$-0.00326$** $[-0.00400, -0.00251]$ ($2.2\times 10^{-17}$) | **$+0.00481$** $[+0.00377, +0.00585]$ ($3.4\times 10^{-19}$) | **$-0.00886$** ($8.0\times 10^{-61}$) | $0.00000$ ($1.000$) |
| $\omega_T \times \phi_X$ | **$+0.00099$** $[+0.00025, +0.00174]$ ($0.009$) | **$-0.00134$** $[-0.00238, -0.00030]$ ($0.012$) | **$-0.00289$** ($2.4\times 10^{-8}$) | $0.00000$ ($1.000$) |
| $\beta_T^{\mathrm{ep}} \times \beta_X^{\mathrm{ep}}$ | $-0.00001$ $[-0.00075, +0.00074]$ ($0.986$) | $+0.00001$ $[-0.00103, +0.00105]$ ($0.985$) | $+0.00005$ ($0.928$) | **$-0.00685$** ($1.5\times 10^{-25}$) |
| All cross-channel ($\beta \times \omega_T, \beta \times \phi_X$) | $|\text{eff}| \le 0.00002$ ($p \ge 0.955$) | $|\text{eff}| \le 0.00003$ ($p \ge 0.952$) | $|\text{eff}| \le 0.00005$ ($p \ge 0.928$) | $0.00000$ ($1.000$) |

**Conclusion:** Decoupling establishes a sharp separation of channels under the `combined` persistence baseline: **100% of the macro shifts previously attributed to coupled $(\beta_T, \beta_X)$ in Experiment 7 are caused by signal-acceptance and credibility gating ($\omega_T, \phi_X$, and their interaction $\omega_T \times \phi_X$), whereas the dyadic epistemic softmax weights ($\beta_T^{\mathrm{ep}}, \beta_X^{\mathrm{ep}}$) have zero macro effect ($p > 0.92$) while driving 100% of the micro-level concentration of outgoing epistemic influence (`influence_gini_ep`).** Because this design tests the `combined` Watts–Strogatz baseline with independent trait draws, causal extrapolation to strongly homophilic or trait-correlated networks would require separate factorial runs in those regimes.
