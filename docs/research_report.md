# Research Report: Hidden Dissent, Visible Consensus

## Executive Summary

When individuals hide private doubts behind public compliance, a group can display near-unanimous consensus even when a large majority privately disagrees. Using a 20-seed controlled simulation suite in Mesa 3.5, we investigate how private beliefs, multi-hop information diffusion, bounded-confidence social attention, and nonlinear conformity interact to sustain pluralistic ignorance or trigger rapid public cascades.

Four quantitative findings emerge from the simulation experiments:

1. **Counter-evidence alone can deepen hidden dissent when conformity costs are high.** Under the baseline `combined` regime ($c = 2.5$, $\gamma = 4.0$, $q = 0.85$), incoming signals push mean private belief down to $\bar{b}_T = 0.2297$ ($95\%$ CI $[0.2266, 0.2329]$), yet public expression remains locked at $\bar{e}_T = 0.7747$ ($[0.7737, 0.7757]$), leaving $99.75\%$ of agents in hidden dissent. Raising signal quality $q$ from $0.10$ to $0.95$ widens the falsification gap from $0.4415$ to $0.5557$ unless dissent costs fall below the bistability threshold ($c \lesssim 1.33$).
2. **Apparent tipping points are genuinely nonlinear, not smooth linear drift.** Under nonlinear norm salience ($\gamma = 4.0$), the dissent-cost sweep produces a sharp transition around $c = 1.5$ with elevated cross-seed susceptibility ($\chi = 1.4336$) and strong path dependence across initial conditions ($\Delta_{\text{hyst}} = 2.098$). Replacing the S-curve with linear conformity ($\gamma = 1.0$) eliminates pluralistic ignorance ($H_T = 0.0000$ in `combined`), collapses hysteresis ($\Delta_{\text{hyst}} = 0.000$), and reduces the falsification gap to $0.0148$.
3. **Lowering dissent costs breaks pluralistic ignorance rapidly, whereas expression-based rewiring does not.** An exogenous cost reduction at $t = 30$ ($c_i \times 0.25$) collapses public expression from $\bar{e}_{30} = 0.8186$ to $\bar{e}_{80} = 0.1290$ with peak velocity $0.2297$ at the shock step and eliminates hidden dissent ($0.9481 \to 0.0000$). Rewiring $30\%$ of edges toward similar *public* expressions leaves hidden dissent intact ($0.9719$) because dissidents cannot identify one another through conforming speech.
4. **Wide bounded-confidence windows allow false public norms to convert private skepticism.** When agents filter neighbors tightly ($\varepsilon = 0.20$), increasing social influence $\lambda_{\text{soc}}$ leaves private beliefs unaffected ($\bar{b}_T = 0.2057$ for $\lambda_{\text{soc}} \le 0.8$) because conforming neighbors lie outside the attention radius. Under unfiltered attention ($\varepsilon = 1.00$), increasing $\lambda_{\text{soc}}$ from $0.0$ to $1.0$ pulls private beliefs from $0.2057$ to $0.6347$, converting private dissenters into genuine believers.

Because all model parameters are synthetic and uncalibrated, these experiments establish **logical sufficiency inside the model's rules**, not empirical proof about historical revolutions, surveys, or online communities.

---

## 1. Research Questions and Model Summary

This study addresses four complexity-science questions grounded in the literature review (`docs/literature_review.md`) and mathematical specification (`docs/model_specification.md`):

- **RQ1 (Divergence vs. Alignment):** Under what combinations of external evidence quality, bounded-confidence attention, and reputational cost does public consensus mask widespread private dissent?
- **RQ2 (Genuine Nonlinearity):** Are the model's abrupt cascades and regime shifts driven by genuine nonlinear bistability and hysteresis ($\gamma > 1$), or could a linear conformity rule ($\gamma = 1$) produce similar behavior?
- **RQ3 (Structural & Visibility Effects):** How strongly do network topology (Erdős–Rényi, Watts–Strogatz, Barabási–Albert, and homophilic stochastic block models) and unequal influence weights alter signal circulation and falsification gaps?
- **RQ4 (Institutional vs. Structural Shocks):** When a population is trapped in pluralistic ignorance, how do an exogenous drop in dissent costs and observable-only network rewiring compare in triggering public change?

In the implemented Mesa 3.5 model (`HiddenDissentModel` and `OpinionAgent`), $N = 80$ agents occupy a simple undirected graph and execute a five-phase synchronous step over $T = 80$ steps. Each agent $i$ holds an **unobservable** private belief $b_i(t) \in [0, 1]$ anchored to $b_i(0)$ with stubbornness $\lambda_{\text{anchor}}$ and an **observable** public expression $e_i(t) \in [0, 1]$. No agent or rewiring rule ever reads $b_j(t)$ for $j \neq i$. Private beliefs update via bounded-confidence averaging over neighbors' public expressions ($\mathcal{A}_i(t) = \{j \in \mathcal{N}(i) : |e_j(t) - b_i(t)| \le \varepsilon\}$) combined with multi-hop diffused packets about `true_state` ($v_{\text{true}}$). Public expressions solve the closed-form best response $e_i(t+1) = \frac{b_i(t+1) + c_i(t)\,g_\gamma(\bar{e}_i^{\text{norm}}(t))}{1 + c_i(t)}$ across all neighbors $\mathcal{N}(i)$, where $g_\gamma(m) = \frac{m^\gamma}{m^\gamma + (1-m)^\gamma}$.

---

## 2. Experimental Design and Statistical Protocol

All results reported here come from the full 20-seed execution (`scripts/run_experiments.py --full`, seeds `100..119`) stored as 12 CSV datasets and 8 summary figures in `results/`. Across every condition, seed-level dispersion is summarized via `hidden_dissent.analysis.summarize_across_seeds` using sample mean, sample standard deviation (`ddof=1`), median, interquartile range (IQR), and $95\%$ Student-$t$ confidence intervals ($df = 19$):

1. **Benchmark Scenarios (`scenarios_summary.csv`, `scenarios_timeseries.csv`):** All five canonical presets (`info_only`, `social_influence`, `conformity_dissent`, `combined`, `institutional_shock`) plus `institutional_shock_rewire` ($30\%$ edge rewiring at $T_{\text{shock}} = 30$ with `shock_homophily = 0.80`).
2. **Dissent Cost & Nonlinearity Diagnostics (`sweep_dissent_cost.csv`, `nonlinearity_diagnostics.csv`):** Sweep of $c \in \{0.0, 0.5, \dots, 4.0\}$ around the `combined` baseline for both $\gamma = 4.0$ and linear $\gamma = 1.0$, recording Sarle's bimodality coefficient ($BC$), seed susceptibility ($\chi = N \cdot \operatorname{Var}_{ddof=0}(\bar{e}_T)$), and `max_cascade_velocity`.
3. **Path-Dependent Hysteresis (`hysteresis.csv`):** Independent 20-seed ensembles under `conformity_dissent` ($\mu_{b,0} = 0.32$) initialized on a high public branch ($\mu_{e,0} = 0.90$) versus a low public branch ($\mu_{e,0} = 0.10$) across $c \in [0, 4.0]$ for $\gamma = 4.0$ and $\gamma = 1.0$, integrated via trapezoidal `hysteresis_area` ($\Delta_{\text{hyst}}$).
4. **Information Quality & 2D Interaction (`sweep_signal_quality.csv`, `sensitivity_2d.csv`):** One-dimensional sweep of $q \in [0.10, 0.95]$ and a $7 \times 7$ grid over $c \in [0.0, 4.0] \times q \in [0.10, 0.95]$ around `combined`.
5. **Social Influence $\times$ Bounded Confidence (`sweep_social_influence.csv`):** Factorial sweep over $\varepsilon \in \{0.20, 0.40, 1.00\}$ and $\lambda_{\text{soc}} \in \{0.0, 0.2, 0.4, 0.6, 0.8, 1.0\}$.
6. **Network Topology, Homophily & Unequal Influence (`sweep_network_homophily.csv`, `sweep_influence_mode.csv`):** Comparison of `erdos_renyi`, `watts_strogatz`, `barabasi_albert`, and `homophilic_sbm` ($h \in \{0.0, 0.3, 0.6, 0.9\}$), plus `uniform`, `degree`, and `lognormal` influence weights across `watts_strogatz`, `barabasi_albert`, and `homophilic_sbm` ($h = 0.7$).
7. **OAT Sensitivity & Structural Ablations (`sensitivity_oat.csv`, `ablations_summary.csv`):** $\pm 20\%$ one-at-a-time perturbations of seven continuous parameters around `combined` (evaluated via `compute_oat_sensitivity`), plus `convex_fj` vs. `bayesian_log_odds` across `info_only`, `social_influence`, and `combined`, and $\gamma = 1.0$ vs. $\gamma = 4.0$ across `conformity_dissent`, `combined`, and `institutional_shock`.

---

## 3. Quantitative Results

### 3.1 Benchmark Scenarios and Institutional Shocks

Table 1 summarizes final-step ($t = 80$) outcomes across the six scenario suites (`scenarios_summary.csv`), corresponding to the trajectories in `results/fig1_scenarios_trajectories.png` and `results/fig7_institutional_shock.png`.

| Scenario | $\bar{b}_T$ Mean (SD) [95% CI] | $\bar{e}_T$ Mean (SD) [95% CI] | $G_T$ Mean (SD) [95% CI] | Hidden Dissent $H_T$ Mean (SD) [Med, IQR] | Consensus Index Mean (SD) | Max Cascade Velocity Mean (SD) |
|---|---|---|---|---|---|---|
| `info_only` | $0.4011$ $(0.0068)$ $[0.3979, 0.4043]$ | $0.4011$ $(0.0068)$ $[0.3979, 0.4043]$ | $0.0000$ $(0.0000)$ $[0.0000, 0.0000]$ | $0.0000$ $(0.0000)$ $[0.0000, 0.0000]$ | $0.9913$ $(0.0015)$ | $0.1636$ $(0.0059)$ |
| `social_influence` | $0.4909$ $(0.0173)$ $[0.4828, 0.4990]$ | $0.4909$ $(0.0173)$ $[0.4828, 0.4990]$ | $0.0000$ $(0.0000)$ $[0.0000, 0.0000]$ | $0.0000$ $(0.0000)$ $[0.0000, 0.0000]$ | $0.9775$ $(0.0086)$ | $0.0018$ $(0.0010)$ |
| `conformity_dissent` | $0.3447$ $(0.0096)$ $[0.3402, 0.3492]$ | $0.8349$ $(0.0025)$ $[0.8338, 0.8361]$ | $0.4903$ $(0.0071)$ $[0.4869, 0.4936]$ | $0.8069$ $(0.0348)$ $[0.8000, 0.0406]$ | $0.9942$ $(0.0009)$ | $0.0166$ $(0.0047)$ |
| `combined` | $0.2297$ $(0.0068)$ $[0.2266, 0.2329]$ | $0.7747$ $(0.0021)$ $[0.7737, 0.7757]$ | $0.5450$ $(0.0047)$ $[0.5428, 0.5472]$ | $0.9975$ $(0.0051)$ $[1.0000, 0.0000]$ | $0.9972$ $(0.0005)$ | $0.0526$ $(0.0049)$ |
| `institutional_shock` | $0.2253$ $(0.0073)$ $[0.2219, 0.2287]$ | $0.1290$ $(0.0042)$ $[0.1270, 0.1309]$ | $0.0963$ $(0.0031)$ $[0.0949, 0.0978]$ | $0.0000$ $(0.0000)$ $[0.0000, 0.0000]$ | $0.9969$ $(0.0007)$ | $0.2297$ $(0.0041)$ |
| `institutional_shock_rewire` | $0.2715$ $(0.0089)$ $[0.2673, 0.2756]$ | $0.8159$ $(0.0023)$ $[0.8148, 0.8170]$ | $0.5444$ $(0.0066)$ $[0.5413, 0.5475]$ | $0.9719$ $(0.0181)$ $[0.9750, 0.0250]$ | $0.9982$ $(0.0005)$ | $0.0212$ $(0.0044)$ |

In the two zero-dissent-cost baselines (`info_only` and `social_influence`), public expression tracks private belief identically ($G_T = 0.0000$, `signed_falsification_bias = 0.0000`). In `info_only`, diffused signals around $v_{\text{true}} = 0.20$ pull mean private belief from $0.75$ down to $0.4011$ (plateauing above $0.20$ due to stubbornness $\lambda_{\text{anchor}} = 0.25$, with $357.6 \pm 85.4$ signal transfers at step $80$). In `social_influence`, bounded confidence ($\varepsilon = 0.40$) leaves modest private dispersion (`private_polarization = 0.0738`, `consensus_index = 0.9775`).

Once high dissent cost ($c = 3.0$) and nonlinear norm salience ($\gamma = 4.0$) enter in `conformity_dissent`, public expression stabilizes near $\bar{e}_T = 0.8349$ (`consensus_index = 0.9942`, `public_polarization = 0.0380`) while $80.69\%$ of agents privately disagree (`signed_falsification_bias = +0.4903`). Adding active counter-evidence in `combined` ($\eta = 0.20, q = 0.85, v_{\text{true}} = 0.15$) persuades private minds downward ($\bar{b}_T = 0.2297$, `private_polarization = 0.0917`) yet fails to dislodge the public norm ($\bar{e}_T = 0.7747$), pushing hidden dissent to $99.75\%$ (median $1.0000$).

Figure 7 (`results/fig7_institutional_shock.png`) and the step-level trajectories in `scenarios_timeseries.csv` reveal why the two shocks diverge at $T_{\text{shock}} = 30$:

- **Pre-shock state ($t = 30$):** Both shock variants evolve identically up to step $30$, sitting in deep pluralistic ignorance ($\bar{b}_{30} = 0.2821$, $\bar{e}_{30} = 0.8186$, $G_{30} = 0.5366$, $H_{30} = 0.9481$).
- **Institutional cost drop (`institutional_shock`, $c_i \times 0.25$):** At $t = 31$, $\bar{e}$ immediately drops to $0.5890$ (peak jump velocity $0.2297$, `peak_step = 30.0`), crosses $0.5215$ at $t = 32$, collapses to $0.2084$ by $t = 35$ ($H_{35} = 0.0038$), and settles at $\bar{e}_{80} = 0.1290$ with `signed_falsification_bias = -0.0963` (agents slightly exaggerate rejection relative to $\bar{b}_{80} = 0.2253$). Notably, $\bar{b}(t)$ shows a brief upward bump at $t = 32$ ($0.3115$, vs. $0.2826$ at $t = 31$) because falling public expressions briefly pass into agents' $\varepsilon = 0.35$ bounded-confidence window from above before dropping toward $0.13$.
- **Observable network rewiring (`institutional_shock_rewire`):** Rewiring $30\%$ of edges based on public expression similarity leaves $\bar{e}_{80} = 0.8159$ and $H_{80} = 0.9719$ virtually untouched. Because dissidents already mimic the majority publicly (`public_polarization` falls to $0.0208$), homophilic rewiring on $e_i$ cannot cluster hidden dissidents together.

### 3.2 Dissent Cost, Nonlinearity Diagnostics, and Hysteresis

To test whether the sharp drop in `institutional_shock` and the transition across dissent costs represent genuine nonlinear bistability rather than smooth linear adjustment, Table 2 compares $\gamma = 4.0$ against the linear ablation $\gamma = 1.0$ across `sweep_dissent_cost.csv`, `nonlinearity_diagnostics.csv`, and `hysteresis.csv` (visualized in `results/fig2_dissent_cost_nonlinearity.png` and `results/fig3_hysteresis_loop.png`).

| $\gamma$ | Cost $c$ | $\bar{b}_T$ Mean (SD) | $\bar{e}_T$ Mean (SD) [95% CI] | $G_T$ Mean (SD) | $H_T$ Mean (SD) | $BC$ | $\chi = N\operatorname{Var}(\bar{e}_T)$ | Max Vel. | Hyst. $\bar{e}_T^{\text{high}}$ vs. $\bar{e}_T^{\text{low}}$ |
|---|---|---|---|---|---|---|---|---|---|
| `1.0` | `0.0` | $0.2057$ $(0.0040)$ | $0.2057$ $(0.0040)$ $[0.2039, 0.2076]$ | $0.0000$ $(0.0000)$ | $0.0000$ $(0.0000)$ | $0.4423$ | $0.0012$ | $0.5608$ | $0.3227$ vs. $0.3227$ |
| `1.0` | `1.0` | $0.2058$ $(0.0038)$ | $0.2059$ $(0.0030)$ $[0.2044, 0.2073]$ | $0.0104$ $(0.0008)$ | $0.0000$ $(0.0000)$ | $0.4998$ | $0.0007$ | $0.2803$ | $0.3229$ vs. $0.3229$ |
| `1.0` | `1.5` | $0.2058$ $(0.0038)$ | $0.2059$ $(0.0028)$ $[0.2046, 0.2072]$ | $0.0124$ $(0.0010)$ | $0.0000$ $(0.0000)$ | $0.5010$ | $0.0006$ | $0.2242$ | $0.3229$ vs. $0.3229$ |
| `1.0` | `2.5` | $0.2058$ $(0.0038)$ | $0.2059$ $(0.0027)$ $[0.2047, 0.2072]$ | $0.0148$ $(0.0012)$ | $0.0000$ $(0.0000)$ | $0.5005$ | $0.0005$ | $0.1601$ | $0.3230$ vs. $0.3230$ |
| `1.0` | `4.0` | $0.2058$ $(0.0038)$ | $0.2060$ $(0.0026)$ $[0.2048, 0.2072]$ | $0.0167$ $(0.0013)$ | $0.0000$ $(0.0000)$ | $0.4890$ | $0.0005$ | $0.1120$ | $0.3231$ vs. $0.3230$ |
| `4.0` | `0.0` | $0.2057$ $(0.0040)$ | $0.2057$ $(0.0040)$ $[0.2039, 0.2076]$ | $0.0000$ $(0.0000)$ | $0.0000$ $(0.0000)$ | $0.4423$ | $0.0012$ | $0.5608$ | $0.3227$ vs. $0.3227$ |
| `4.0` | `0.5` | $0.1726$ $(0.0038)$ | $0.1151$ $(0.0025)$ $[0.1140, 0.1163]$ | $0.0574$ $(0.0013)$ | $0.0000$ $(0.0000)$ | $0.4175$ | $0.0005$ | $0.3236$ | $0.1859$ vs. $0.1868$ |
| `4.0` | `1.0` | $0.1596$ $(0.0037)$ | $0.0798$ $(0.0018)$ $[0.0790, 0.0807]$ | $0.0798$ $(0.0019)$ | $0.0000$ $(0.0000)$ | $0.4068$ | $0.0003$ | $0.2051$ | $0.2688$ vs. $0.1315$ |
| `4.0` | `1.5` | $0.2616$ $(0.0270)$ | $0.6438$ $(0.1373)$ $[0.5796, 0.7081]$ | $0.3914$ $(0.0707)$ | $0.9500$ $(0.2236)$ | $0.9974$ | $1.4336$ | $0.1339$ | $0.7438$ vs. $0.1023$ |
| `4.0` | `2.0` | $0.2382$ $(0.0070)$ | $0.7345$ $(0.0027)$ $[0.7332, 0.7358]$ | $0.4963$ $(0.0043)$ | $0.9981$ $(0.0046)$ | $0.5833$ | $0.0006$ | $0.0865$ | $0.7834$ vs. $0.0840$ |
| `4.0` | `2.5` | $0.2297$ $(0.0068)$ | $0.7747$ $(0.0021)$ $[0.7737, 0.7757]$ | $0.5450$ $(0.0047)$ | $0.9975$ $(0.0051)$ | $0.4821$ | $0.0003$ | $0.0526$ | $0.8116$ vs. $0.0714$ |
| `4.0` | `3.0` | $0.2123$ $(0.0053)$ | $0.8001$ $(0.0014)$ $[0.7995, 0.8008]$ | $0.5879$ $(0.0039)$ | $0.9963$ $(0.0059)$ | $0.4890$ | $0.0001$ | $0.0272$ | $0.8339$ vs. $0.0622$ |
| `4.0` | `3.5` | $0.2070$ $(0.0049)$ | $0.8221$ $(0.0011)$ $[0.8215, 0.8226]$ | $0.6151$ $(0.0038)$ | $0.9969$ $(0.0069)$ | $0.5032$ | $0.0001$ | $0.0088$ | $0.8517$ vs. $0.0552$ |
| `4.0` | `4.0` | $0.2059$ $(0.0047)$ | $0.8401$ $(0.0010)$ $[0.8397, 0.8406]$ | $0.6343$ $(0.0038)$ | $0.9994$ $(0.0028)$ | $0.4429$ | $0.0001$ | $0.0089$ | $0.8664$ vs. $0.0495$ |

The contrast between $\gamma = 4.0$ and $\gamma = 1.0$ is decisive:

- **Linear baseline ($\gamma = 1.0$):** Across all $c \in [0, 4.0]$, $\bar{e}_T$ stays flat at $0.2057$–$0.2060$, $H_T = 0.0000$, susceptibility stays below $0.0012$, $BC$ remains below $0.503$ (under the $5/9 \approx 0.556$ threshold), and the two initial expression branches ($e_0 = 0.90$ vs. $0.10$) converge to identical steady states ($\Delta_{\text{hyst}} = 0.000$).
- **Nonlinear S-curve ($\gamma = 4.0$):** Between $c = 1.0$ and $c = 1.5$, mean public expression jumps by $+0.5640$ ($0.0798 \to 0.6438$) and hidden dissent jumps from $0.0000$ to $0.9500$. At the $c = 1.5$ transition, seed susceptibility spikes over $1000$-fold to $\chi = 1.4336$ and $BC = 0.9974$. Inspecting the 20 seeds at $c = 1.5$ explains this spike: $19$ seeds remain trapped on the upper branch ($\bar{e}_T \in [0.6649, 0.6906]$, $H_T = 1.0$), while `seed=112` tips to the lower branch ($\bar{e}_T = 0.0610$, $H_T = 0.0$). Note statistically that a $19$-vs-$1$ split inflates skewness $g_1^2$ in Sarle's $BC$, so $BC$ alone should not be over-interpreted without inspecting the seed distribution.
- **Confirmed bistability and hysteresis:** The `hysteresis.csv` protocol (`results/fig3_hysteresis_loop.png`) provides clean confirmation free of skewness artifacts. At $c = 1.0$ on the high branch, $15$ seeds collapse to $[0.1262, 0.1335]$ while $5$ seeds remain on the upper branch ($[0.6825, 0.6982]$, yielding median $0.1297$, IQR $0.1425$). From $c = 1.5$ through $c = 4.0$, *all* $20$ high-branch seeds remain above $0.74$ while *all* $20$ low-branch seeds stay below $0.11$, generating a hysteresis loop area $\Delta_{\text{hyst}} = 2.098$ (versus $0.000$ for $\gamma = 1.0$). Note also that high `max_cascade_velocity` at $c = 0.0$ ($0.5608$) simply reflects immediate step-1 relaxation from $e_0 = 0.85$ to $b_1$ when conformity is turned off, whereas post-shock velocity in `institutional_shock` ($0.2297$ at $\gamma = 4.0$ vs. $0.1341$ at $\gamma = 1.0$) reflects an endogenous cascade triggered mid-run.

### 3.3 Information Quality and the Cost–Quality Interaction

Table 3 reports the one-dimensional `signal_quality` sweep (`sweep_signal_quality.csv`) under `combined` ($c = 2.5$).

| Signal Quality $q$ | $\bar{b}_T$ Mean (SD) [95% CI] | $\bar{e}_T$ Mean (SD) [95% CI] | $G_T$ Mean (SD) | $H_T$ Mean (SD) | Signal Transfers Mean (SD) |
|---|---|---|---|---|---|
| `0.10` | $0.3793$ $(0.0143)$ $[0.3726, 0.3860]$ | $0.8208$ $(0.0043)$ $[0.8188, 0.8228]$ | $0.4415$ $(0.0100)$ | $0.7206$ $(0.0379)$ | $8.80$ $(3.96)$ |
| `0.25` | $0.3585$ $(0.0159)$ $[0.3510, 0.3659]$ | $0.8145$ $(0.0048)$ $[0.8123, 0.8167]$ | $0.4560$ $(0.0111)$ | $0.7219$ $(0.0413)$ | $35.50$ $(12.21)$ |
| `0.40` | $0.3172$ $(0.0145)$ $[0.3103, 0.3240]$ | $0.8020$ $(0.0044)$ $[0.8000, 0.8041]$ | $0.4849$ $(0.0102)$ | $0.7775$ $(0.0388)$ | $79.65$ $(20.62)$ |
| `0.55` | $0.2821$ $(0.0170)$ $[0.2741, 0.2901]$ | $0.7912$ $(0.0052)$ $[0.7887, 0.7936]$ | $0.5091$ $(0.0118)$ | $0.8556$ $(0.0443)$ | $133.90$ $(36.85)$ |
| `0.70` | $0.2529$ $(0.0102)$ $[0.2481, 0.2576]$ | $0.7821$ $(0.0032)$ $[0.7806, 0.7836]$ | $0.5292$ $(0.0070)$ | $0.9650$ $(0.0268)$ | $224.70$ $(69.32)$ |
| `0.85` | $0.2297$ $(0.0068)$ $[0.2266, 0.2329]$ | $0.7747$ $(0.0021)$ $[0.7737, 0.7757]$ | $0.5450$ $(0.0047)$ | $0.9975$ $(0.0051)$ | $284.80$ $(57.74)$ |
| `0.95` | $0.2139$ $(0.0063)$ $[0.2110, 0.2169]$ | $0.7697$ $(0.0020)$ $[0.7687, 0.7706]$ | $0.5557$ $(0.0043)$ | $1.0000$ $(0.0000)$ | $364.85$ $(81.27)$ |

At fixed $c = 2.5$, raising $q$ from $0.10$ to $0.95$ increases multi-hop signal circulation more than $40$-fold ($8.80 \to 364.85$) and pulls private beliefs down from $0.3793$ to $0.2139$, yet public expression shifts by only $-0.0511$ ($0.8208 \to 0.7697$). Because public norms remain stuck on the upper attractor, stronger evidence increases the falsification gap ($0.4415 \to 0.5557$) and drives hidden dissent to $1.0000$.

The $7 \times 7$ `sensitivity_2d.csv` heatmap (`results/fig4_sensitivity_2d_heatmap.png`) clarifies when information quality *can* break visible consensus:

- **Low cost ($c \le 0.67$):** The population always converges to low public expression ($\bar{e}_T \in [0.1001, 0.32]$) with zero hidden dissent ($H_T \le 0.0025$).
- **Boundary cost ($c = 1.3333$):** Signal quality triggers a sharp transition. For $q \in [0.10, 0.6667]$, $\bar{e}_T$ stays high ($0.7691 \to 0.6958$) while hidden dissent climbs from $0.3431$ to $0.9725$. At $q = 0.8083$, seeds split across branches ($\bar{e}_T = 0.4635$, $\text{SD} = 0.2987$, $H_T = 0.6481$), and at $q = 0.9500$, all seeds tip to $\bar{e}_T = 0.0665$ with $H_T = 0.0000$.
- **High cost ($c \ge 2.00$):** Even $q = 0.95$ fails to tip public consensus ($\bar{e}_T = 0.7317$ at $c = 2.00$, $\bar{e}_T = 0.8393$ at $c = 4.00$), locking $100\%$ of agents into hidden dissent.

### 3.4 Social Influence and Bounded Confidence

In `sweep_social_influence.csv`, varying $\lambda_{\text{soc}} \in [0.0, 1.0]$ across $\varepsilon \in \{0.20, 0.40, 1.00\}$ uncovers a striking interaction between selective attention and false consensus:

- **Narrow attention ($\varepsilon = 0.20$):** Across $\lambda_{\text{soc}} \in [0.0, 0.8]$, private beliefs stay fixed at $\bar{b}_T = 0.2057$ (`SD = 0.0046`), `private_polarization = 0.0409`, and $H_T = 1.0000$ (nudging only to $\bar{b}_T = 0.2091$, $H_T = 0.9881$ at $\lambda_{\text{soc}} = 1.0$). Because neighbors' conforming public expressions ($e_j \approx 0.77$) exceed $|e_j - b_i| > 0.20$, bounded confidence shields private beliefs from peer conformity.
- **Moderate attention ($\varepsilon = 0.40$):** As $\lambda_{\text{soc}}$ increases from $0.0$ to $1.0$, $\bar{b}_T$ rises from $0.2057$ to $0.3103$ (`95% CI [0.3049, 0.3157]`), `private_polarization` rises more than fourfold from $0.0409$ to $0.1888$, and hidden dissent drops from $1.0000$ to $0.6950$ (`[0.6807, 0.7093]`) as agents with higher initial beliefs fall within $0.40$ of conforming neighbors and drift upward.
- **Unfiltered attention ($\varepsilon = 1.00$):** Without selective filtering, agents treat neighbors' falsified expressions as genuine social evidence. Raising $\lambda_{\text{soc}}$ from $0.0 \to 0.2 \to 0.6 \to 1.0$ pulls $\bar{b}_T$ monotonically upward ($0.2057 \to 0.3567 \to 0.5341 \to 0.6347$, `[0.6329, 0.6364]`), collapsing hidden dissent from $1.0000$ to $0.0900$ ($\lambda_{\text{soc}} = 0.6$) and $0.0000$ ($\lambda_{\text{soc}} \ge 0.8$). In this regime, sustained public compliance converts private skepticism into sincere endorsement.

### 3.5 Network Structure, Homophily, and Unequal Influence

Table 4 summarizes `sweep_network_homophily.csv` and `sweep_influence_mode.csv` (`results/fig5_network_homophily_influence.png`) under the `combined` baseline.

| Condition | $\bar{b}_T$ Mean (SD) | $\bar{e}_T$ Mean (SD) | $G_T$ Mean (SD) [95% CI] | $H_T$ Mean (SD) | Signal Transfers Mean (SD) |
|---|---|---|---|---|---|
| `erdos_renyi` (uniform) | $0.2335$ $(0.0103)$ | $0.7746$ $(0.0043)$ | $0.5411$ $(0.0074)$ $[0.5376, 0.5445]$ | $0.9963$ $(0.0059)$ | $440.00$ $(131.60)$ |
| `watts_strogatz` (uniform) | $0.2297$ $(0.0068)$ | $0.7747$ $(0.0021)$ | $0.5450$ $(0.0047)$ $[0.5428, 0.5472]$ | $0.9975$ $(0.0051)$ | $284.80$ $(57.74)$ |
| `barabasi_albert` (uniform) | $0.2269$ $(0.0111)$ | $0.7740$ $(0.0038)$ | $0.5471$ $(0.0073)$ $[0.5437, 0.5505]$ | $0.9994$ $(0.0028)$ | $579.25$ $(168.41)$ |
| `homophilic_sbm (h=0.0)` | $0.2263$ $(0.0081)$ | $0.7718$ $(0.0033)$ | $0.5455$ $(0.0073)$ $[0.5421, 0.5489]$ | $0.9944$ $(0.0076)$ | $448.60$ $(123.42)$ |
| `homophilic_sbm (h=0.3)` | $0.2310$ $(0.0082)$ | $0.7745$ $(0.0028)$ | $0.5435$ $(0.0066)$ $[0.5404, 0.5466]$ | $0.9981$ $(0.0046)$ | $523.85$ $(173.45)$ |
| `homophilic_sbm (h=0.6)` | $0.2297$ $(0.0086)$ | $0.7734$ $(0.0046)$ | $0.5437$ $(0.0066)$ $[0.5406, 0.5468]$ | $0.9963$ $(0.0071)$ | $480.15$ $(88.48)$ |
| `homophilic_sbm (h=0.9)` | $0.2279$ $(0.0096)$ | $0.7738$ $(0.0037)$ | $0.5459$ $(0.0062)$ $[0.5430, 0.5489]$ | $0.9944$ $(0.0086)$ | $397.85$ $(148.41)$ |
| `barabasi_albert` (`degree` / `lognormal`) | $0.2263$ / $0.2278$ | $0.7739$ / $0.7740$ | $0.5476$ / $0.5462$ | $0.9994$ / $1.0000$ | — |
| `homophilic_sbm` (`degree` / `lognormal`, $h=0.7$) | $0.2321$ / $0.2292$ | $0.7752$ / $0.7742$ | $0.5430$ / $0.5451$ | $0.9975$ / $0.9975$ | — |
| `watts_strogatz` (`degree` / `lognormal`) | $0.2297$ / $0.2290$ | $0.7747$ / $0.7745$ | $0.5450$ / $0.5455$ | $0.9975$ / $0.9981$ | — |

In `combined`, all four network families, all SBM homophily levels ($h \in [0, 0.9]$), and all three influence-weight modes (`uniform`, `degree`, `lognormal`) yield nearly indistinguishable final falsification gaps ($G_T \in [0.5411, 0.5476]$) and hidden dissent fractions ($H_T \in [0.9944, 1.0000]$) with overlapping $95\%$ CIs. That null result is informative: although graph structure sharply alters **raw packet circulation** (`barabasi_albert` transmits $579.25$ packets vs. $284.80$ in `watts_strogatz`, and high SBM segregation $h = 0.9$ reduces transfers from $523.85$ at $h=0.3$ to $397.85$), random seeding ($\eta = 0.20$ across $80$ steps) saturates private belief updating across topologies while $c = 2.5$ dominates public expression uniformly. Topology and hub weighting would play a far larger role under sparse localized seeding (`signal_seed_mode = "fixed"`) or near the $c \approx 1.33$–$1.5$ phase boundary.

### 3.6 One-at-a-Time Sensitivity and Structural Ablations

Around the `combined` baseline ($G_T = 0.5450$, $\bar{e}_T = 0.7747$, $H_T = 0.9975$), Table 5 reports the $\pm 20\%$ OAT sensitivity results from `sensitivity_oat.csv` and `compute_oat_sensitivity` (`results/fig6_oat_sensitivity_tornado.png`).

| Parameter (Baseline) | Low / High Perturbed | $G_T$ Low / High (Swing) | Norm. Sens. on $G_T$ | $\bar{e}_T$ Low / High (Swing) | Norm. Sens. on $\bar{e}_T$ |
|---|---|---|---|---|---|
| `dissent_cost` (`2.50`) | `2.00` / `3.00` | $0.4963$ / $0.5879$ ($0.0916$) | $+0.4202$ | $0.7345$ / $0.8001$ ($0.0656$) | $+0.2119$ |
| `confidence_bound` (`0.35`) | `0.28` / `0.42` | $0.5613$ / $0.5113$ ($0.0499$) | $-0.2290$ | $0.7670$ / $0.7902$ ($0.0232$) | $+0.0750$ |
| `signal_quality` (`0.85`) | `0.68` / `1.00`* | $0.5260$ / $0.5606$ ($0.0346$) | $+0.1686$ | $0.7836$ / $0.7673$ ($0.0163$) | $-0.0559$ |
| `social_influence` (`0.35`) | `0.28` / `0.42` | $0.5584$ / $0.5366$ ($0.0218$) | $-0.1000$ | $0.7684$ / $0.7786$ ($0.0103$) | $+0.0331$ |
| `norm_nonlinearity` (`4.00`) | `3.20` / `4.80` | $0.5310$ / $0.5493$ ($0.0183$) | $+0.0838$ | $0.7647$ / $0.7777$ ($0.0130$) | $+0.0421$ |
| `stubbornness` (`0.20`) | `0.16` / `0.24` | $0.5500$ / $0.5407$ ($0.0093$) | $-0.0428$ | $0.7723$ / $0.7768$ ($0.0044$) | $+0.0143$ |
| `signal_rate` (`0.20`) | `0.16` / `0.24` | $0.5417$ / $0.5449$ ($0.0032$) | $+0.0148$ | $0.7763$ / $0.7747$ ($0.0016$) | $-0.0051$ |

*\*`signal_quality` $+20\%$ is upper-clipped at $1.00$.*

Dissent cost dominates local sensitivity for both $G_T$ (`+0.4202`) and $\bar{e}_T$ (`+0.2119`), followed by `confidence_bound` (`-0.2290` on $G_T$, because wider attention pulls private beliefs closer to high public expression) and `signal_quality` (`+0.1686` on $G_T$, because cleaner counter-signals push private beliefs further away from the trapped public norm).

Finally, `ablations_summary.csv` (`results/fig8_belief_update_ablation.png`) evaluates structural robustness across belief-update rules and norm nonlinearity:

- **`convex_fj` vs. `bayesian_log_odds`:** In `info_only` ($\bar{b}_T = 0.4011$ vs. $0.4017$) and `social_influence` ($\bar{b}_T = 0.4909$ vs. $0.4896$), both baselines agree within overlapping $95\%$ CIs. In `combined`, `bayesian_log_odds` pulls private beliefs slightly lower ($\bar{b}_T = 0.1924$, $[0.1895, 0.1953]$ vs. $0.2297$, $[0.2266, 0.2329]$) because extreme log-odds around `true_state = 0.15` outweigh moderate initial beliefs ($0.32$) more strongly than arithmetic pooling. Public conformity still traps expression ($\bar{e}_T = 0.7626$ vs. $0.7747$), raising $G_T$ slightly from $0.5450$ to $0.5701$ ($H_T = 1.0000$ vs. $0.9975$).
- **Linear ($\gamma = 1.0$) vs. Nonlinear ($\gamma = 4.0$) conformity:** Switching $\gamma$ from $4.0$ to $1.0$ eliminates pluralistic ignorance across all three conformity scenarios: `conformity_dissent` drops from $\bar{e}_T = 0.8349$ ($H_T = 0.8069$) to $\bar{e}_T = 0.3230$ ($H_T = 0.0150$, matching $\bar{b}_T = 0.3227$); `combined` drops from $\bar{e}_T = 0.7747$ ($H_T = 0.9975$) to $\bar{e}_T = 0.2059$ ($H_T = 0.0000$); and `institutional_shock` never develops pre-shock pluralistic ignorance ($\bar{e}_T = 0.2681 \approx \bar{b}_T = 0.2682$, $H_T = 0.0000$).

---

## 4. Critical Discussion: Limitations, Alternative Explanations, and Empirical Boundaries

### 4.1 Structural Limitations of the Model

1. **Myopic best-response agents without strategic foresight:** Agents optimize single-step compromise utility against current neighbor expressions $\bar{e}_i^{\text{norm}}(t)$. Real actors often engage in forward-looking coordination, private whispering inside trusted dyads, or inverse Bayesian inference (discounting peers' public praise when they know dissent is costly).
2. **Exogenous, static conformity costs:** Unlike Centola, Willer, and Macy (2005), where agents vary endogenously in secondary sanctioning behavior, here $c_i(t)$ changes only through an external shock. The model therefore cannot explain how regimes endogenously lose enforcement capacity as compliance erodes.
3. **Synchronous vs. asynchronous timing:** Simultaneous updates (`compute_next_state` $\to$ `commit_next_state`) keep fixed points clean, yet also make post-shock cascades occur in roughly five synchronized steps ($t = 30 \to 35$ in `institutional_shock`). Asynchronous or heterogeneous-clock updating would likely spread cascades over longer, noisier durations.
4. **Continuous $[0, 1]$ compromise vs. discrete public acts:** Continuous $e_i(t)$ lets agents soften their endorsement incrementally (e.g., $\bar{e}_T = 0.7747$ vs. $0.8349$), whereas binary choices (protest vs. stay home, vote yes vs. no) can create even sharper threshold bottlenecks.

### 4.2 Alternative Explanations for Observed Regimes

Several numerical patterns admit mechanical or statistical explanations that should be separated from substantive social claims:

- **Skewness sensitivity of Sarle's $BC$:** At $c = 1.5$ ($\gamma = 4.0$), $BC = 0.9974$ reflects $19$ seeds on the upper branch and $1$ seed on the lower branch—where high skewness $g_1^2$ drives $BC$ upward. The independent-branch hysteresis test ($\Delta_{\text{hyst}} = 2.098$) and the $5$-vs-$15$ split at $c = 1.0$ provide much stronger evidence of genuine bistability than $BC$ alone.
- **Why topology mattered little in the `combined` sweep:** The invariance across Erdős–Rényi, Watts–Strogatz, Barabási–Albert, and homophilic SBM reflects two experimental design choices: random signal seeding across $20\%$ of nodes every step (`signal_rate = 0.20`) and a strong conformity parameter ($c = 2.5$) far from the critical boundary ($c \approx 1.33$–$1.5$). Under localized seeding (`signal_seed_mode = "fixed"`) or near criticality, hubs and homophilic bottlenecks would likely exert stronger leverage.
- **Why `bayesian_log_odds` shifted `combined` slightly downward:** Because $\operatorname{logit}_\delta(0.15) \approx -1.73$ has larger magnitude than $\operatorname{logit}_\delta(0.32) \approx -0.75$, repeated signal packets near $0.15$ weigh more heavily in log-odds space than in convex arithmetic averaging. This is a geometric property of the log-odds scale rather than a behavioral shift.

### 4.3 What This Model Cannot Establish Empirically

Nothing in these simulations constitutes empirical evidence about real-world societies, authoritarian regimes, organizational groupthink, or online polarization. Parameters such as $c = 2.5$, $\gamma = 4.0$, $\varepsilon = 0.35$, and $q = 0.85$ are dimensionless abstractions uncalibrated to survey measurements, behavioral experiments, or historical records. What the model establishes is strictly **theoretical coherence**: given Friedkin–Johnsen belief anchoring, unobservable private beliefs, bounded-confidence attention, and nonlinear conformity payoffs, persistent pluralistic ignorance, counter-productive evidence effects, and abrupt post-shock cascades follow necessarily—and vanish when the nonlinear conformity mechanism is linearized ($\gamma = 1.0$). Any empirical application would require independent measurement of private attitudes (e.g., list experiments or anonymous surveys), perceived social norms, and sanction structures outside the simulation itself.
