# Limitations and Scope Boundaries

This document states the structural, mathematical, and empirical limitations of *Hidden Dissent, Visible Consensus*, along with alternative explanations for the patterns observed in simulation.

---

## 1. Structural and Behavioral Assumptions

1. **Myopic, non-strategic agents:**  
   In every step, agents optimize a one-step quadratic trade-off against their *current* observed neighbor expressions $\bar{e}_i^{\text{norm}}(t)$. Real people often anticipate future sanctions, infer that peers are engaging in preference falsification (discounting unanimous public statements as coerced), or privately coordinate coalitions before speaking out. None of those forward-looking or inverse-inference behaviors are represented.

2. **Exogenous, static conformity cost (unless shocked):**  
   Dissent cost $c_i(t)$ is an exogenous scalar parameter (fixed at initialization or scaled once at $T_{\text{shock}}$). In real groups, conformity pressure can arise endogenously through *secondary enforcement*—where agents sanction peers who deviate in order to signal their own loyalty (Centola, Willer & Macy, 2005). Because $c_i$ is fixed here, the model cannot generate self-reinforcing cascades of endogenous punishment from $c_i = 0$.

3. **Bounded-confidence filtering on a single continuous dimension $[0, 1]$:**  
   Opinions and expressions live on a single bounded interval $[0, 1]$ with a sharp threshold $|e_j(t) - b_i(t)| \le \varepsilon$. Real attitudes are often multi-dimensional, discrete (e.g., binary vote/protest choices), or filtered smoothly rather than via a hard step cutoff.

4. **Strict synchronous updates:**  
   All agents compute `next_state` simultaneously from step-$t$ values and commit together. Asynchronous or event-driven updating can change transient timing and boundary behavior near threshold tipping points.

5. **Static network topology (except during rewiring/bridge shocks):**  
   Outside `shock_type="network_rewire"` and `"community_bridge"`, edges and dyadic attributes $(T_{ij}, R_{ij})$ remain constant throughout the run. Real interpersonal trust and tie strength co-evolve dynamically with observed agreement, betrayal, and information accuracy.

6. **Exogenous structural blocks vs. endogenous homophily:**  
   The `homophilic_sbm` topology assigns agents to two blocks by node ID (`node_id < N/2`) with exogenous intra/inter-block tie probabilities. This represents structural segregation, not endogenous sorting driven by shared demographics or latent beliefs.

---

## 2. Sensitivity to Mathematical Functional Forms

1. **Dependence of bistability and hysteresis on midpoint slope $\gamma = g'(0.5)$:**  
   Hysteresis and sudden tipping transitions are driven by the local steepness of the norm-salience map $g_\gamma(m)$ around $m = 0.5$ relative to $(1 + c)/c$. At $\gamma = 1$, both Hill and slope-matched logistic reduce to $g_1(m) = m$ and eliminate bistability (`hysteresis_area = 0.0001`). Once matched on midpoint slope $g'(0.5) = \gamma$ via $\kappa^*(\gamma)$, Hill and boundary-normalised logistic produce closely matched hysteresis areas (`2.0266` vs. `1.9792` at $\gamma = 4.0$) and collective transitions (`v_max = 0.235` vs. `0.234`). Nevertheless, $\gamma$ itself remains a stylized tuning parameter rather than an empirically measured psychological constant.

2. **Non-observability of emergence under aligned initialization:**  
   When $e_i(0) = b_i(0)$ and counter-evidence around $v_{\text{true}} = 0.15$ is active, population-wide pluralistic ignorance ($H_T$) remains small ($0.000$–$0.056$). Large-scale hidden dissent in this model requires pre-existing divergence ($\bar{e}_0 \neq \bar{b}_0$) or noise-driven symmetry breaking without counter-evidence.

3. **Threshold sensitivity of `hidden_dissent_fraction`:**  
   Defining hidden dissent relative to $\tau = 0.50$ makes the count sensitive to where beliefs cluster relative to $0.50$. In `conformity_dissent`, shifting $\tau$ across $\{0.35, 0.50, 0.65\}$ moves `hidden_dissent_fraction` from `0.604` to `0.814` to `0.978` even though the underlying distribution of $(b_i, e_i)$ is unchanged. Reporting continuous `mean_falsification_gap` alongside threshold sweeps mitigates—but does not eliminate—this boundary dependence.

4. **Small macro effect of softmax influence weights across network topologies:**  
   Although `heterogeneous` softmax weights concentrate outgoing influence strongly (Epistemic Gini `0.249` vs. `0.093`, 200 matched seeds), Experiment 7 (100 seeds across WS, BA, and SBM) shows that `age_percentile` and `relationship_strength` weights have negligible independent or interaction effects ($|\text{eff}| \le 0.0024$), and `trust`/`topic_experience_score` weights shift $G_T$ by $\le 0.0051$. Heterogeneous node weights matter mainly when paired with trust-gated evidence weighting ($\omega_T > 0$) or structural bottlenecks (weak bridges between segregated SBM communities).

5. **Symmetric tie strength ($R_{ij} = R_{ji}$) and synthetic attributes:**  
   Relationship strength is modelled as a symmetric dyadic property (Granovetter, 1973) while trust $T_{ij}$ is directed and asymmetric (Mayer et al., 1995). In settings with strongly one-sided emotional attachment, asymmetric $R_{ij}$ could behave differently. Likewise, `age_percentile` and `topic_experience_score` are synthetic normalised variables on $(0, 1)$, not empirical demographic measurements.

---

## 3. Empirical Non-Identifiability and Data Limitations

1. **No empirical calibration:**  
   Every numerical default in `SimulationConfig` is either a conventional ABM choice, an illustrative assumption, an experimental tuning value, or loosely literature-informed. None are estimated from observed human panels.

2. **Non-identifiability of private beliefs from observational data:**  
   By construction, the same observable trajectory of public expressions $\bar{e}(t)$ can correspond to genuine private agreement ($b_i \approx e_i$) or widespread hidden dissent ($b_i \ll e_i$ under high $c$). Without an independent private measurement (e.g., anonymous polling, list experiments, or incentivized private elicitation), observational social-media or voting traces cannot identify $b_i(t)$ or distinguish `dissent_cost` from genuine persuasion.

3. **Lack of joint network + directed trust + private/public panel data:**  
   As documented in `docs/empirical_relevance.md`, existing public datasets either capture repeated opinions and generalized trust without whole-network links (GSS, ANES, ESS) or capture sociocentric ties without repeated private-vs-public divergence and directed trust (Add Health public-use, MIT Social Evolution, NetSense, Swiss StudentLife).

---

## 4. Alternative Explanations Not Distinguished by This Model

If a real community exhibits apparent consensus alongside later public reversal, this model focuses on **conformity-cost hysteresis** and **trust-gated evidence rejection**. Alternative explanations that can produce similar macro patterns include:

- **Genuine private persuasion followed by norm lag:** People privately change their minds slowly, and public rhetoric updates only after leadership turnover or media framing shifts.
- **Rational Bayesian herding (informational cascades):** Agents agree publicly not out of social fear ($c_i$), but because they infer that earlier speakers hold superior private information (Banerjee, 1992; Bikhchandani et al., 1992).
- **Selective attrition / spiral of silence exit:** Dissenters leave the community or stop speaking rather than remaining and falsifying their preferences.
- **Coordinated mobilization or focal events:** A visible public signal (such as a protest or elite split) provides common knowledge that lowers perceived risk simultaneously, rather than gradual dyadic diffusion.
