# Scientific Audit and Decision Log

This document records the core modelling decisions made during the scientific revision of *Hidden Dissent, Visible Consensus* (from v1 to v2). Each decision states: (1) the prior approach, (2) its scientific justification, (3) its limitations, (4) reasonable alternatives, (5) the chosen minimal defensible design, and (6) the observed experimental impact.

---

## D1. Separating Emergence, Persistence, and Transitions

1. **Prior approach (v1):** The `conformity_dissent` and `combined` presets initialized agents with $\mu_{b,0} = 0.32$ and $\mu_{e,0} = 0.85$.
2. **Scientific justification:** Models pre-existing pluralistic ignorance (e.g., an inherited public norm that most citizens privately reject).
3. **Limitations:** Initializing $\bar{e}_0 \neq \bar{b}_0$ builds the private–public gap into $t=0$. It can test *persistence*, but it cannot establish that hidden dissent *emerges* from initially aligned beliefs.
4. **Reasonable alternatives:** Initialize all scenarios with $e_i(0) = b_i(0)$, or maintain three explicitly separated experimental families.
5. **Recommended minimal defensible approach:** Partition scenarios into **Family A: Emergence** (`init_expression_mean=None`, enforcing $e_i(0) = b_i(0)$ across symmetric, skewed, and polarized belief distributions), **Family B: Persistence** ($\mu_{b,0} = 0.32, \mu_{e,0} = 0.85$), and **Family C: Transitions** (mid-run shocks at $T_{\text{shock}} = 30$).
6. **Experimental impact:** Emergence runs show that population-wide pluralistic ignorance ($H_T \ge 0.80$) does **not** spontaneously emerge from aligned initial states when localized counter-evidence is active ($H_T \le 0.056$; $0.011$–$0.025$ at $c = 2.5$). Even without counter-evidence, only symmetric initial beliefs with high $c$ generate moderate local falsification ($H_T = 0.159$–$0.231$). Large-scale hidden dissent in this model is primarily a persistence phenomenon.

---

## D2. Heterogeneous, Relationship-Dependent Influence

1. **Prior approach (v1):** Scalar node weight $w_j$ (`uniform`, `degree`, or `lognormal`), identical for every receiver $i$.
2. **Scientific justification:** Captures global differences in status or structural visibility with minimal complexity.
3. **Limitations:** Ignores dyadic asymmetry: receiver $i$ may trust neighbor $j$ deeply while neighbor $k$ distrusts $j$.
4. **Reasonable alternatives:** A dense $N \times N$ interaction matrix, or directed edge attributes $(T_{ij}, R_{ij})$ stored on a synchronized `nx.DiGraph` paired with source node attributes $(A_j, X_j, C_j)$ and normalized per receiver via softmax.
5. **Recommended minimal defensible approach:** Store directed trust $T_{ij} \neq T_{ji}$ (following Mayer et al., 1995, where receiver $i$'s willingness to rely on source $j$ is inherently directional) alongside symmetric relationship strength $R_{ij} = R_{ji}$ (following Granovetter, 1973, where tie strength is a shared structural/interactional property of tie $\{i, j\}$) on `model.relationship_graph: nx.DiGraph` (edge `(j, i)` denotes source $j \to$ receiver $i$). Compute live exponential potentials $v_{j \to i}$ and normalize within each receiver's neighborhood, retaining `"additive"` aggregation as an ablation. Keeping $R_{ij}$ symmetric avoids an unmotivated extra degree of freedom while preserving a clear conceptual separation between shared structural closeness and asymmetric interpersonal trust.
6. **Experimental impact:** Produces heterogeneous local weights (raising epistemic Gini from `0.093` to `0.249` across 200 matched seeds) while reducing bit-for-bit to the equal-influence baseline when all $\beta = 0$ or all attributes are uniform.

---

## D3. Separating Epistemic and Normative Influence

1. **Prior approach (v1):** A single weight $w_j$ governed both bounded-confidence belief averaging ($\bar{e}_i^{\text{att}}$) and normative social pressure ($\bar{e}_i^{\text{norm}}$).
2. **Scientific justification:** Minimal parameter count.
3. **Limitations:** Conflates Deutsch & Gerard's (1955) *informational* (epistemic) influence—where expertise and trust guide what someone believes to be true—with *normative* influence—where closeness, visibility, or authority drive outward compliance.
4. **Reasonable alternatives:** Independent random weights, or two separate $\beta$ vectors ($\beta^{\text{ep}}, \beta^{\text{norm}}$) over the same source and dyadic attributes.
5. **Recommended minimal defensible approach:** Parameterize separate weights $\alpha^{\text{ep}}_{j \to i}(t)$ (normalized over $\mathcal{A}_i(t)$ using $\beta^{\text{ep}}$) and $\alpha^{\text{norm}}_{j \to i}$ (normalized over $\mathcal{N}(i)$ using $\beta^{\text{norm}}$), retaining $\beta^{\text{ep}} = \beta^{\text{norm}}$ as an equal-parameter comparison.
6. **Experimental impact:** Enables testing epistemic-only vs. normative-only influence regimes (Experiment 1) and isolates whether expertise/trust shifts beliefs while centrality/closeness sustains compliance.

---

## D4. Age, Experience, Centrality, Trust, Relationship Strength, and Susceptibility

1. **Prior approach (v1):** None of $A_j, X_j, T_{ij}, R_{ij}, \chi_i$ existed; degree entered only via `influence_mode="degree"`.
2. **Scientific justification:** Kept v1 compact.
3. **Limitations:** Could not test competing hypotheses about age versus topic-specific expertise, trust versus closeness, or receiver susceptibility.
4. **Reasonable alternatives:** Detailed life-cycle or endogenous learning models for each trait, versus minimal $[0, 1]$ normalized synthetic attributes.
5. **Recommended minimal defensible approach:** Represent synthetic normalised `age_percentile` $A_j \in (0, 1)$, `topic_experience_score` $X_j \in (0, 1)$, centrality $C_j \in [0, 1]$, directed trust $T_{ij} \in [0, 1]$, symmetric tie strength $R_{ij} = R_{ji} \in [0, 1]$, and receiver epistemic susceptibility $\chi_i$ scaling `social_influence` (since receiver-only terms inside a softmax ratio cancel mathematically). Control $\operatorname{Corr}(A_j, X_j) = \rho_{AX}$ via a Gaussian copula and test `age_effect_mode` $\in \{\text{zero}, \text{positive}, \text{negative}, \text{inverted\_u}\}$ so age superiority is never hardcoded. Label `age_percentile` and `topic_experience_score` explicitly as synthetic normalised characteristics, not demographic measurements.
6. **Experimental impact:** Allows single-mechanism isolation (Experiment 3) and collinearity checks (Experiment 2), demonstrating that dyadic influence shares respond sharply to $(\beta_A, \beta_X, \text{age\_effect\_mode})$ even when macro population means shift modestly.

---

## D5. Decoupled Information Diffusion

1. **Prior approach (v1):** A single `signal_quality` $q$ scaled measurement noise $\sigma_{\text{sig}}(1-q)$, forwarding probability $p_{\text{tx}} q$, and belief-update acceptance weight $\lambda_{\text{info}} \bar{q}$.
2. **Scientific justification:** Simple monotonic proxy for signal quality.
3. **Limitations:** Conflated objective signal accuracy with transmission reliability and receiver trust, making it impossible to model accurate signals from untrusted sources or weak-tie transmission bottlenecks.
4. **Reasonable alternatives:** Full Bayesian signal-source inference, or explicit functional separation of the five stages.
5. **Recommended minimal defensible approach:** Decouple (1) `info_accuracy` $a_{\text{info}} \to$ noise $\sigma_{\text{sig}}(1 - a_{\text{info}})$, (2) `source_credibility` $\kappa_j = (1 - \phi_X)\kappa_0 + \phi_X X_j$, (3) `receiver_trust` $T_{ij}$, (4) tie-modulated forwarding $p^{\text{tx}}_{j \to i} = \operatorname{clip}(p_{\text{tx}}(1 + \theta_R(2R_{ij}-1)), 0, 1)$, and (5) best-weight relaxation BFS exposure tracking. Seed receipt uses $\kappa_0$ (`base_source_credibility`) so an agent's own experience does not weight external signals, and relay weight uses $(1-\omega_T)\kappa_j + \omega_T T_{ij}$ without double-counting.
6. **Experimental impact:** Enables clean $2 \times 2$ comparisons in Experiment 4 (showing trust-gating blocks accurate information when $\omega_T = 1, \mu_T = 0.15$) and weak-tie bridging tests in Experiment 3.

---

## D6. Renaming `bayesian_log_odds` to `weighted_logit_pooling`

1. **Prior approach (v1):** `belief_update_mode="bayesian_log_odds"` averaged $\delta$-clipped log-odds of $b_i(0), b_i(t), \bar{e}_i^{\text{att}}(t), \bar{s}_i(t)$.
2. **Scientific justification:** Provided a nonlinear alternative to linear arithmetic pooling (`convex_fj`).
3. **Limitations:** The equation specifies no prior distribution, likelihood function $P(s \mid \theta)$, or conditional-independence derivation; calling it "Bayesian" overstates its mathematical basis.
4. **Reasonable alternatives:** Construct a full conjugate Beta-Bernoulli or Gaussian likelihood network model, or rename the existing rule accurately.
5. **Recommended minimal defensible approach:** Rename `"bayesian_log_odds"` $\to$ `"weighted_logit_pooling"` across code, config, tests, and documentation, retaining `"convex_fj"` as the canonical baseline.
6. **Experimental impact:** Eliminates misleading Bayesian terminology while preserving the robustness check (Experiment 8 shows `weighted_logit_pooling` yields slightly stronger pull toward `true_state=0.15`, e.g., $\bar{b}_T = 0.192$ vs. $0.228$, without altering qualitative regime conclusions).

---

## D7. Clarifying Network Homophily vs. Structural Block Assortativity

1. **Prior approach (v1):** `homophilic_sbm` assigned blocks by node ID (`node_id < N/2`) with $p_{\text{in/out}} = p_{\text{avg}}(1 \pm h)$.
2. **Scientific justification:** Preserves expected mean degree $k$ across varying $h$.
3. **Limitations:** Exogenous structural block assortativity by node index is not endogenous identity-based or opinion-based homophily.
4. **Reasonable alternatives:** Add a separate attribute-homophily rewiring generator, or label the current mechanism accurately and distinguish it from observable-expression rewiring.
5. **Recommended minimal defensible approach:** Label `homophilic_sbm` explicitly as **exogenous structural block assortativity**, separate it from **observable-expression rewiring** (`shock_type="network_rewire"`, which reads only $e_u, e_v$ and never $b_u, b_v$) and **weak-tie bridge strength** (`weak_bridge_strength`), without adding speculative graph-formation parameters.
6. **Experimental impact:** Prevents conflating exogenous block boundaries with endogenous opinion homophily while testing community bridging (Experiment 3 and Family C).

---

## D8. Slope-Matched Nonlinear Conformity Comparison ($g_\gamma$ Hill vs. Logistic)

1. **Prior approach (v1 & early v2):** v1 defaulted to Hill exponent $\gamma = 4.0$ and compared only against $\gamma = 1.0$. An early v2 draft introduced a normalised logistic curve with $\kappa = 2\gamma$, which had midpoint derivative $g'(0.5) = (\gamma/2)/\tanh(\gamma/2) \approx 2.075$ at $\gamma = 4.0$—roughly half the Hill slope ($g'(0.5) = \gamma = 4.0$)—confounding functional form with steepness.
2. **Scientific justification:** Comparing alternative S-curves requires controlling their local slope at the bifurcation midpoint $m = 0.5$ and preserving identical boundary values $g(0)=0, g(1)=1$, symmetry $g(1-m)=1-g(m)$, and linear limit $g_1(m) = m$.
3. **Limitations:** Even with matched midpoint slopes, Hill and normalised logistic differ slightly in tail curvature (Hill has zero endpoint derivative for $\gamma > 1$; normalised logistic retains a small positive endpoint slope).
4. **Reasonable alternatives:** Match integrated $L_2$ distance, match inflection-point slope $g'(0.5) = \gamma$, or test piecewise-linear thresholds.
5. **Recommended minimal defensible approach:** Match midpoint slopes analytically by solving $(\kappa^*(\gamma)/4)/\tanh(\kappa^*(\gamma)/4) = \gamma$ for $\gamma > 1$ (with exact linear limit $g_1(m) = m$ at $\gamma = 1$) via `slope_matched_logistic_kappa(gamma)`, and sweep $\gamma \in \{1, 1.5, 2, 3, 4, 6, 8\}$ across both functions with 100 matched seeds on persistence, hysteresis, and `institutional_shock` transitions.
6. **Experimental impact:** Under the controlled slope-matched comparison, **hysteresis, persistent false consensus, and collective dissent-cost transitions are robust across both functional forms**: at $\gamma = 4.0, c = 2.5$, Hill and slope-matched logistic yield $G_T = 0.546$ vs. $0.541$ (paired diff $-0.0051$, $H_T = 1.000$ in both), hysteresis areas $2.0266$ vs. $1.9792$, and `institutional_shock` collapse velocities $0.235$ vs. $0.234$. Bistability is governed by the local midpoint slope $\gamma$ relative to $(1+c)/c$, not by the algebraic Hill formula.

---

## D9. Focused Outcome Metrics and Epistemic Estimation Error (`belief_mae`, `belief_rmse`)

1. **Prior approach (v1):** Used `consensus_index` ($1 - 4\operatorname{Var}(e)$), `private_polarization` ($\operatorname{Std}(b)$), a single `hidden_dissent_fraction` at $\tau = 0.5$, and no formal estimation-error metrics against `true_state`.
2. **Scientific justification:** Compact summary metrics.
3. **Limitations:** `1 - 4 Var(e)` equals $1.0$ even when every agent expresses $0.5$ (pure uncertainty, not consensus); $\operatorname{Std}(b)$ cannot distinguish uniform dispersion from two-camp bipolarization; $\tau = 0.5$ is arbitrary for agents clustered near $0.5$; and conflating subjective attitudes with estimation error against `true_state` is conceptually inaccurate.
4. **Reasonable alternatives:** Proliferate dozens of redundant metrics, or rename precisely and add targeted non-overlapping indicators with clear epistemic scope.
5. **Recommended minimal defensible approach:** Rename `consensus_index` $\to$ `public_expression_concentration` and `private/public_polarization` $\to$ `private/public_dispersion`; add `private_bipolarity` ($4 f_- f_+ (\mu_+ - \mu_-)^2$), `directional_agreement`, `mean_belief_shift`, `belief_mae`, `belief_rmse`, `community_belief_gap`, `signal_exposure_fraction`, and threshold sensitivity checks at $\tau \in \{0.35, 0.50, 0.65\}$. Clarify explicitly that `belief_mae` and `belief_rmse` measure estimation error against `true_state` in evidence-active scenarios (`signal_rate > 0, info_weight > 0`), whereas zero-signal scenarios represent subjective attitudes where deviation from `true_state` is not estimation error.
6. **Experimental impact:** Directly demonstrates the conceptual fix in Family B (`social_influence` yields `public_expression_concentration = 0.978` around $\bar{e}_T = 0.495$), quantifies estimation error in Exp 4 (`belief_mae` rises by $+0.1179$ under low trust vs. $+0.0247$ under low accuracy at $\lambda_{\text{soc}} = 0.6$), and documents $\tau$-sensitivity in `conformity_dissent` ($H_T = 0.604 \to 0.814 \to 0.978$).

---

## D10. Traceable Parameter Provenance and Synthetic Distributions

1. **Prior approach (v1):** Defaults (`80`, `0.35`, `2.5`, `4.0`, `0.85`, etc.) were presented without classifying which came from empirical estimates versus model tuning.
2. **Scientific justification:** Standard practice in exploratory ABMs.
3. **Limitations:** Leaves ambiguity about whether defaults represent empirical measurements.
4. **Reasonable alternatives:** Attempt ad-hoc calibration from incomplete survey data, or explicitly classify every parameter by evidence tier and label synthetic distributions transparently.
5. **Recommended minimal defensible approach:** Maintain an explicit 8-column provenance table for every field in `SimulationConfig`, classify each as `Empirical estimate`, `Literature-informed`, `Conventional modelling choice`, `Illustrative assumption`, or `Experimental tuning value`, and generate synthetic $A, X, T, R, \chi$ with documented sensitivity analyses (`docs/parameter_justification.md`).
6. **Experimental impact:** Makes clear that **zero** parameters in this model are empirically calibrated constants, preventing overclaiming while focusing interpretation on comparative statics and sensitivity bounds.
