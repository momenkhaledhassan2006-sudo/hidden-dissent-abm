# Mathematical Model: A First-Principles Guide

This guide explains every mathematical idea, symbol, and equation in *Hidden Dissent, Visible Consensus* from first principles. It is written for a reader comfortable with undergraduate algebra, basic probability and statistics, and introductory Python, without assuming prior experience in agent-based modelling (ABM) or computational social science.

---

## 1. Plain-English Conceptual Primers

Before introducing any formal equations, here are the twelve mathematical and statistical concepts used throughout the model.

### 1.1 Weighted Averages
A plain average treats every number equally: the average of $0.20$ and $0.80$ is $\frac{0.20 + 0.80}{2} = 0.50$. A **weighted average** gives different items different importance (*weights*). If the first number has weight $3$ and the second has weight $1$, the weighted average is:
$$\frac{3 \times 0.20 + 1 \times 0.80}{3 + 1} = \frac{1.40}{4} = 0.35.$$
Notice that dividing by the sum of the weights ($3 + 1 = 4$) guarantees the answer stays between the smallest and largest input values ($0.20$ and $0.80$). Throughout this model, beliefs are updated as weighted averages of an agent's anchor, current belief, neighbors' public expressions, and external information.

### 1.2 Normalisation
**Normalisation** rescales a list of positive numbers so that they sum to $1$ (or lie inside a fixed interval such as $[0, 1]$). Suppose an agent listens to three neighbors whose raw "influence scores" are $2$, $4$, and $4$. Dividing each score by their total ($2 + 4 + 4 = 10$) gives normalised shares $0.20$, $0.40$, and $0.40$. Normalised shares act like percentages of attention: regardless of whether an agent has $2$ neighbors or $20$ neighbors, the total weight given to all neighbors sums to $1.0$.

### 1.3 Logarithms and Log-Odds
If an event has probability or stance $p \in (0, 1)$, its **odds** are $\frac{p}{1 - p}$. For example, $p = 0.80$ gives odds $\frac{0.80}{0.20} = 4$ ("$4$ to $1$ in favor"), while $p = 0.50$ gives odds $1$, and $p = 0.20$ gives odds $0.25$. Taking the natural logarithm gives the **log-odds** (also called the **logit**):
$$\operatorname{logit}(p) = \ln\!\left(\frac{p}{1 - p}\right).$$
Log-odds are symmetric around $0$: $\operatorname{logit}(0.50) = 0$, $\operatorname{logit}(0.80) \approx +1.386$, and $\operatorname{logit}(0.20) \approx -1.386$. The reverse operation, mapping any real number $z \in (-\infty, \infty)$ back into $(0, 1)$, is the **logistic sigmoid** (or *expit*):
$$\sigma(z) = \frac{1}{1 + e^{-z}}.$$
Working in log-odds space prevents extreme values near $0$ or $1$ from behaving linearly when pooling evidence.

### 1.4 Probability Distributions
A **probability distribution** describes how likely different numerical outcomes are. Two distributions appear in this model:
- **Normal (Gaussian) distribution $\mathcal{N}(\mu, \sigma^2)$:** A symmetric bell curve centered at mean $\mu$ with spread (standard deviation) $\sigma$. About $68\%$ of draws fall within $\mu \pm \sigma$ and $95\%$ within $\mu \pm 2\sigma$. Because beliefs and expressions live in $[0, 1]$, Gaussian draws are clipped (clamped) to $[0, 1]$.
- **Uniform distribution $\mathcal{U}(0, 1)$:** Every value between $0$ and $1$ is equally likely. A random threshold test $u < p$ with $u \sim \mathcal{U}(0, 1)$ succeeds with probability $p$ (a **Bernoulli trial**).

### 1.5 Random Variables
A **random variable** is a quantity whose value is determined by a random draw rather than fixed ahead of time—for example, the initial belief $b_i(0)$ of agent $i$, or the noise $\xi_u$ added to an information signal. In code, pseudo-random draws are produced by a seeded random number generator (`self.rng`), so the sequence of random variables is repeatable whenever the same seed is supplied.

### 1.6 Directed vs. Undirected Graphs
A **graph** $G = (V, E)$ consists of a set of nodes $V$ (here, agents $0, \dots, N-1$) connected by edges $E$ (social ties).
- In an **undirected graph**, a connection between $i$ and $j$ is symmetric: if $i$ is connected to $j$, then $j$ is connected to $i$. Our model uses an undirected graph (`model.graph`) to represent *who can talk to or observe whom*.
- In a **directed graph**, edges have arrows: an edge $j \to i$ ("from source $j$ to receiver $i$") is distinct from $i \to j$. Our model pairs `model.graph` with a directed graph (`model.relationship_graph`) so that *how much $i$ trusts $j$* ($T_{ij}$) can differ from *how much $j$ trusts $i$* ($T_{ji}$).

### 1.7 Network Centrality
**Network centrality** measures how structurally prominent a node is in a network. Here we use **normalised degree centrality**: the number of connections an agent has ($\deg(i)$) divided by the maximum number of connections held by any agent in the population. An agent with centrality $C_j = 1.0$ is the most connected hub in the network; an isolated agent has $C_j = 0.0$.

### 1.8 Nonlinear Functions
A **linear function** changes output at a constant rate—doubling the input doubles the change in output. A **nonlinear function** bends: small changes near a threshold can cause a sudden jump, while changes far from the threshold barely move the output. In this model, the **norm salience function** $g_\gamma(m)$ is S-shaped when $\gamma > 1$: when neighbors' average public expression $m$ is near $0.5$, small shifts in $m$ produce steep shifts in perceived social pressure; near $0$ or $1$, pressure saturates.

### 1.9 Equilibrium
An **equilibrium** (steady state) is a state where the system stops changing: every agent's next private belief and public expression equal their current ones ($b_i(t+1) = b_i(t)$ and $e_i(t+1) = e_i(t)$). A system can have **multiple equilibria** (bistability): for the exact same parameter values, starting from low public expression settles into a low-expression equilibrium, while starting from high public expression settles into a high-expression equilibrium.

### 1.10 Hysteresis
**Hysteresis** means the system's current state depends on its *history*, not just its current parameters. If you gradually raise dissent cost $c$ and then lower it back down, the population's public expression does not retrace the same path—it stays trapped on the high-conformity branch until $c$ drops well below the level that originally sustained conformity. We measure total separation between high-start and low-start branches using the **hysteresis area** $\Delta_{\text{hyst}}$.

### 1.11 Confidence Intervals
Because simulations use random networks and random signals, running the same experiment with 100 different seeds gives 100 slightly different outcomes. A **95% $t$-confidence interval (95% CI)** uses the sample mean $\bar{y}$, sample standard deviation $s$, and number of seeds $M$ to give a range $\bar{y} \pm t_{0.975,\, M-1}\,\frac{s}{\sqrt{M}}$ quantifying estimation uncertainty across random seeds. Narrower intervals mean the result is stable across seeds.

### 1.12 Sensitivity Analysis
**Sensitivity analysis** checks how strongly a model conclusion changes when we vary one parameter (one-at-a-time, OAT), vary several parameters together (factorial design), or swap an equation for an alternative functional form (e.g., Hill vs. logistic salience). If an outcome disappears under a small parameter tweak or alternative formula, it is fragile rather than robust.

---

## 2. Complete Notation Glossary

Every symbol used in the mathematical specification is defined below before it appears in any equation.

### 2.1 Sets and Indices
| Symbol | Meaning | Domain / Range |
|---|---|---|
| $N$ | Number of agents (`n_agents`) | Integer $\ge 1$ (default $80$) |
| $i, j, k, u$ | Agent / node indices | $\{0, 1, \dots, N-1\}$ |
| $t$ | Discrete simulation step | $\{0, 1, \dots, T\}$ ($T =$ `steps`, default $80$) |
| $V$ | Set of all nodes $\{0, \dots, N-1\}$ | $|V| = N$ |
| $E$ | Undirected social edges $\{u, v\}$ | Simple graph `model.graph` |
| $\mathcal{N}(i)$ | Neighbors of agent $i$ in $G$ | $\{j \in V : \{i, j\} \in E\}$ |
| $\mathcal{A}_i(t)$ | Bounded-confidence attention set of $i$ at step $t$ | $\{j \in \mathcal{N}(i) : |e_j(t) - b_i(t)| \le \varepsilon\}$ |
| $\mathcal{S}_i(t)$ | List of signal packets `(s, r)` received by $i$ at step $t$ | Pairs in $[0, 1] \times [0, 1]$ |
| $\mathcal{S}_i^+(t)$ | Positive-weight signal packets received by $i$ at step $t$ | $\{(s, r) \in \mathcal{S}_i(t) : r > 0\}$ |

### 2.2 Agent and Directed Dyadic State Variables
| Symbol | Python Attribute | Meaning | Domain |
|---|---|---|---|
| $b_i(t)$ | `agent.private_belief` | Unobservable private belief of agent $i$ at step $t$ | $[0, 1]$ |
| $b_i(0)$ | `agent.initial_belief` | Immutable initial private belief anchor of agent $i$ | $[0, 1]$ |
| $e_i(t)$ | `agent.public_expression` | Observable public expression of agent $i$ at step $t$ | $[0, 1]$ |
| $c_i(t)$ | `agent.dissent_cost` | Individual conformity / dissent cost weight | $[0, \infty)$ |
| $w_j^{\text{base}}$ | `agent.influence_weight` | Baseline exogenous node weight (`uniform`, `degree`, `lognormal`) | $(0, \infty)$ |
| $A_j$ | `agent.age_percentile` | Synthetic normalised age percentile of source $j$ (not an empirical demographic measurement) | $[0, 1]$ |
| $X_j$ | `agent.topic_experience_score` | Synthetic normalised topic-experience score of source $j$ | $[0, 1]$ |
| $C_j$ | `agent.centrality` | Normalised degree centrality $\deg(j)/\max_k \deg(k)$ | $[0, 1]$ |
| $\chi_i$ | `agent.susceptibility` | Receiver $i$'s epistemic susceptibility multiplier | $[0, 3]$ (default $1.0$) |
| $T_{ij}$ | `rel_graph[j][i]["trust"]` | Directed trust of receiver $i$ in source $j$ ($T_{ij} \neq T_{ji}$ in general) | $[0, 1]$ |
| $R_{ij}$ | `rel_graph[j][i]["relationship_strength"]` | Symmetric dyadic tie strength between $i$ and $j$ ($R_{ij} = R_{ji}$) | $[0, 1]$ |

### 2.3 Model Parameters
| Symbol | Config Field (`SimulationConfig`) | Meaning | Default |
|---|---|---|---|
| $\rho_{AX}$ | `age_experience_corr` | Target Gaussian-copula correlation between $A_i$ and $X_i$ | $0.0$ |
| $\beta^{\text{ep}}_A, \beta^{\text{ep}}_X, \beta^{\text{ep}}_T, \beta^{\text{ep}}_R, \beta^{\text{ep}}_C$ | `beta_*_ep` | Epistemic weights on $f(A_j), X_j, T_{ij}, R_{ij}, C_j$ | $0.0$ |
| $\beta^{\text{norm}}_A, \beta^{\text{norm}}_X, \beta^{\text{norm}}_T, \beta^{\text{norm}}_R, \beta^{\text{norm}}_C$ | `beta_*_norm` | Normative weights on $f(A_j), X_j, T_{ij}, R_{ij}, C_j$ | $0.0$ |
| $\lambda_{\text{anchor}}$ | `stubbornness` | Weight on initial belief anchor $b_i(0)$ | $0.25$ |
| $\lambda_{\text{soc}}$ | `social_influence` | Baseline weight on bounded-confidence neighbors $\bar{e}_i^{\text{att}}$ | $0.35$ |
| $\lambda_{\text{info}}$ | `info_weight` | Baseline weight on aggregated evidence $\bar{s}_i$ | $0.60$ |
| $\varepsilon$ | `confidence_bound` | Maximum $|e_j(t) - b_i(t)|$ to enter $\mathcal{A}_i(t)$ | $0.35$ |
| $c$ | `dissent_cost` | Mean conformity pressure parameter | $2.5$ |
| $\gamma$ | `norm_nonlinearity` | Nonlinear steepness of norm salience $g_\gamma(m)$ | $4.0$ |
| $\eta$ | `signal_rate` | Fraction/probability of nodes seeded with external evidence per step | $0.20$ |
| $v_{\text{true}}$ | `true_state` | Underlying true state sampled by external signals | $0.15$ |
| $a_{\text{info}}$ | `info_accuracy` | Objective signal accuracy controlling noise | $0.85$ |
| $\sigma_{\text{sig}}$ | `signal_noise_scale` | Maximum noise scale when $a_{\text{info}} = 0$ | $0.35$ |
| $\kappa_0$ | `base_source_credibility` | Baseline credibility assigned to seeds and neutral relays | $0.85$ |
| $\phi_X$ | `credibility_experience_weight` | Share of source experience $X_j$ in source credibility $\kappa_j$ | $0.0$ |
| $\omega_T$ | `info_trust_weight` | Share of receiver trust $T_{ij}$ in packet acceptance | $0.0$ |
| $\theta_R$ | `tx_relationship_weight` | Relationship modulation on edge forwarding probability | $0.0$ |
| $p_{\text{tx}}$ | `p_tx` | Baseline edge forwarding probability | $0.70$ |
| $\delta_{\text{hop}}$ | `delta_hop` | Multiplicative decay per network hop | $0.85$ |
| $L_{\text{ttl}}$ | `signal_ttl` | Maximum hop count (`signal_ttl`) | $3$ |
| $\sigma_{\text{belief}}$ | `belief_noise_std` | Standard deviation of per-step cognitive noise $\nu_{i,t}$ | $0.0$ |
| $\delta$ | `_LOGIT_DELTA` | Clamping margin for `weighted_logit_pooling` | $10^{-4}$ |

### 2.4 Derived Quantities and Outcome Metrics
| Symbol | Meaning |
|---|---|
| $f(A_j)$ | Age transformation curve (`zero`, `positive`, `negative`, `inverted_u`) |
| $v^{\text{ep}}_{j \to i}, v^{\text{norm}}_{j \to i}$ | Unnormalised epistemic and normative influence potentials from $j$ to $i$ |
| $\alpha^{\text{ep}}_{j \to i}(t), \alpha^{\text{norm}}_{j \to i}$ | Normalised epistemic and normative attention shares |
| $\bar{e}_i^{\text{att}}(t), \bar{e}_i^{\text{norm}}(t)$ | Epistemic and normative weighted neighbor expression averages |
| $\kappa_j, p^{\text{tx}}_{j \to i}, r_{\text{next}}$ | Source credibility, edge transmission probability, and hop-discounted acceptance weight |
| $\bar{r}_i(t), \bar{s}_i(t), w_{\text{info}, i}(t)$ | Peak acceptance weight, weighted mean signal, and final evidence weight |
| $g_\gamma(m)$ | Nonlinear norm-salience curve (Hill or logistic) |
| $\bar{b}(t), \bar{e}(t), G_t, H_t$ | Mean private belief, mean public expression, mean falsification gap, hidden dissent fraction |
| $\mathrm{MAE}_t, \mathrm{RMSE}_t$ | Belief estimation error against $v_{\text{true}}$ (applicable when external signals are active) |

---

## 3. Step-by-Step Mathematical Equations

Every core equation below is presented using the same nine-part structure: plain-English idea, individual symbol definitions, purpose, numerical example, step-by-step calculation, parameter sensitivity, assumptions, alternatives, and exact Python code location.

---

### Equation 1: Synthetic Age-Percentile Transformation $f(A_j)$

1. **Plain-English idea:** Before the synthetic normalised `age_percentile` characteristic $A_j \in [0, 1]$ affects how influential a speaker is, we pass it through a shape function $f(A_j)$. Depending on the experiment, `age_percentile` can have no effect, favour higher values, favour lower values, or peak in the middle.
2. **Symbols:**
   - $A_j \in [0, 1]$: synthetic normalised `age_percentile` of source agent $j$ (not an actual demographic measurement in years).
   - $f(A_j)$: transformed score passed into influence potential calculations.
   $$f(A_j) = \begin{cases} 0 & \text{if } \texttt{age\_effect\_mode} = \text{"zero"}, \\ A_j & \text{if } \texttt{age\_effect\_mode} = \text{"positive"}, \\ -A_j & \text{if } \texttt{age\_effect\_mode} = \text{"negative"}, \\ 4 A_j (1 - A_j) & \text{if } \texttt{age\_effect\_mode} = \text{"inverted\_u"}. \end{cases}$$
3. **Why it exists:** Research should test whether age authority helps, hurts, peaks mid-career, or does nothing—rather than hardcoding that older people are always more persuasive.
4. **Numerical example:** Take a middle-aged speaker with $A_j = 0.50$ and an older speaker with $A_j = 0.90$ under `"inverted_u"`.
5. **Step-by-step calculation:**
   - For $A_j = 0.50$: $f(0.50) = 4 \times 0.50 \times (1 - 0.50) = 4 \times 0.50 \times 0.50 = 1.00$.
   - For $A_j = 0.90$: $f(0.90) = 4 \times 0.90 \times (1 - 0.90) = 4 \times 0.90 \times 0.10 = 0.36$.
   - Under `"inverted_u"`, the middle-aged speaker scores $1.00$ while the older speaker scores $0.36$.
6. **Effect of changing a parameter:** Switching `age_effect_mode` from `"positive"` to `"negative"` reverses which end of the age distribution receives higher weight; setting `"zero"` turns age off completely regardless of $\beta_A$.
7. **Assumptions:** Assumes age enters monotonically or symmetrically around $A_j = 0.5$ on a synthetic $[0, 1]$ scale; ignores cohort-specific cultural effects.
8. **Alternatives:** Stepwise age brackets (e.g., youth/adult/senior indicators) or asymmetric splines peaking at $A_j \neq 0.5$.
9. **Exact code location:** `src/hidden_dissent/agent.py`, function `compute_age_effect`, lines `34–45`.

---

### Equation 2: Gaussian Copula for Correlated Age and Experience

1. **Plain-English idea:** In real life, age and topic-specific experience are sometimes correlated (older workers may have more experience) and sometimes unrelated (a young specialist vs. an older novice). A **Gaussian copula** lets us dial the correlation $\rho_{AX}$ between $-1$ and $+1$ while keeping both $A_i$ and $X_i$ cleanly spread between $0$ and $1$.
2. **Symbols:**
   - $z_1, z_2 \sim \mathcal{N}(0, 1)$: two independent standard normal random draws.
   - $\rho_{AX} \in [-1, 1]$: target correlation (`age_experience_corr`).
   - $\Phi(z) = \frac{1}{2}\!\left(1 + \operatorname{erf}(z/\sqrt{2})\right)$: standard normal cumulative distribution function (CDF), mapping any $z \in (-\infty, \infty)$ to $(0, 1)$.
   $$z_X = \rho_{AX} z_1 + \sqrt{1 - \rho_{AX}^2}\, z_2, \qquad A_i = \Phi(z_1), \qquad X_i = \Phi(z_X).$$
3. **Why it exists:** To separate the causal effect of age from the causal effect of expertise in Experiment 2 without conflating them.
4. **Numerical example:** Suppose $\rho_{AX} = 0.60$, $z_1 = 1.00$, and $z_2 = -0.50$.
5. **Step-by-step calculation:**
   - Orthogonal factor: $\sqrt{1 - 0.60^2} = \sqrt{1 - 0.36} = \sqrt{0.64} = 0.80$.
   - Correlated latent score: $z_X = 0.60(1.00) + 0.80(-0.50) = 0.60 - 0.40 = 0.20$.
   - Map through $\Phi$: $A_i = \Phi(1.00) \approx 0.8413$ and $X_i = \Phi(0.20) \approx 0.5793$.
6. **Effect of changing a parameter:** Increasing $\rho_{AX}$ toward $+1$ makes $z_X \approx z_1$ so age and experience track together; setting $\rho_{AX} = 0$ makes $z_X = z_2$ (completely independent); $\rho_{AX} = -0.7$ makes younger agents systematically more experienced (e.g., on a new technology topic).
7. **Assumptions:** Assumes marginal distributions of $A_i$ and $X_i$ are uniform on $(0, 1)$ with a Gaussian rank-dependence structure.
8. **Alternatives:** Bivariate truncated normal directly on $[0, 1]^2$, or empirical joint sampling from survey age–education tables.
9. **Exact code location:** `src/hidden_dissent/network.py`, helper `_norm_cdf` (lines `22–24`) and function `generate_agent_attributes` (lines `111–148`).

---

### Equation 3: Live Epistemic and Normative Influence Potentials $v^{\text{ep}}_{j \to i}, v^{\text{norm}}_{j \to i}$

1. **Plain-English idea:** Before deciding how much agent $i$ listens to neighbor $j$, we compute two separate unnormalised "importance scores" (potentials): one for **private belief updating** (*epistemic*, $v^{\text{ep}}_{j \to i}$) and one for **public conformity pressure** (*normative*, $v^{\text{norm}}_{j \to i}$). A high score means source $j$ stands out strongly to receiver $i$.
2. **Symbols:**
   - $w_j^{\text{base}} > 0$: baseline exogenous node weight (`influence_weight`, $1.0$ in `uniform` and `heterogeneous` modes).
   - $f(A_j), X_j, C_j$: source $j$'s transformed age, experience, and centrality.
   - $T_{ij}, R_{ij}$: receiver $i$'s directed trust in $j$ and tie strength with $j$.
   - $\beta^m_A, \beta^m_X, \beta^m_T, \beta^m_R, \beta^m_C$: mechanism weights for $m \in \{\text{ep}, \text{norm}\}$.
   - **Exponential form** (`influence_aggregation="exponential"`, default):
     $$v^m_{j \to i} = w_j^{\text{base}} \exp\!\Big(\beta^m_A f(A_j) + \beta^m_X X_j + \beta^m_T T_{ij} + \beta^m_R R_{ij} + \beta^m_C C_j\Big), \quad m \in \{\text{ep}, \text{norm}\}.$$
   - **Additive form** (`influence_aggregation="additive"`, robustness ablation):
     $$v^m_{j \to i} = w_j^{\text{base}} \max\!\Big(10^{-6},\; 1.0 + \beta^m_A f(A_j) + \beta^m_X X_j + \beta^m_T T_{ij} + \beta^m_R R_{ij} + \beta^m_C C_j\Big).$$
3. **Why it exists:** Grounded in Deutsch and Gerard (1955), informational (epistemic) influence and social (normative) influence need not come from the same people—expertise and trust can drive belief revision while closeness and hub status drive public compliance. Using $\exp(\cdot)$ guarantees strictly positive potentials and recovers equal influence ($v = 1$) whenever all $\beta = 0$.
4. **Numerical example:** Let $w_j^{\text{base}} = 1.0$, `age_effect_mode="positive"`, $A_j = 0.4$, $X_j = 0.8$, $T_{ij} = 0.9$, $R_{ij} = 0.2$, $C_j = 0.5$, and suppose epistemic weights are $(\beta^{\text{ep}}_A, \beta^{\text{ep}}_X, \beta^{\text{ep}}_T, \beta^{\text{ep}}_R, \beta^{\text{ep}}_C) = (0.5, 1.5, 1.5, 0.5, 0.5)$.
5. **Step-by-step calculation:**
   - Linear score: $\text{score}_{\text{ep}} = 0.5(0.4) + 1.5(0.8) + 1.5(0.9) + 0.5(0.2) + 0.5(0.5) = 0.20 + 1.20 + 1.35 + 0.10 + 0.25 = 3.10$.
   - Exponential potential: $v^{\text{ep}}_{j \to i} = 1.0 \times \exp(3.10) \approx 22.198$.
   - By contrast, under the additive rule: $v^{\text{ep, add}}_{j \to i} = 1.0 \times (1.0 + 3.10) = 4.10$.
6. **Effect of changing a parameter:** Raising $\beta^{\text{ep}}_X$ amplifies differences between high- and low-experience speakers exponentially; setting all $\beta = 0$ gives $\exp(0) = 1.0$ for every neighbor, reducing identically to the equal-influence baseline.
7. **Assumptions:** Traits enter additively in the log-potential (multiplicatively in $v^m_{j \to i}$) without built-in interaction terms inside the exponent. Potentials are computed *live* at every step so shocks to attributes take effect immediately.
8. **Alternatives:** Additive linear weighting (`influence_aggregation="additive"`), tested directly in Experiment 8b; rank-based or thresholded tie weights.
9. **Exact code location:** `src/hidden_dissent/agent.py`, function `compute_directed_potentials`, lines `48–98`.

---

### Equation 4: Softmax-Style Normalisation $\alpha^{\text{ep}}_{j \to i}(t)$ and $\alpha^{\text{norm}}_{j \to i}$

1. **Plain-English idea:** Raw potentials $v_{j \to i}$ can be $22.2$ or $3.4$, which cannot be used directly in an average. We divide each neighbor's potential by the sum of all considered neighbors' potentials so that the final weights sum to $1$.
2. **Symbols:**
   - $\mathcal{A}_i(t) = \{j \in \mathcal{N}(i) : |e_j(t) - b_i(t)| \le \varepsilon\}$: neighbors whose *public expression* falls within receiver $i$'s bounded-confidence radius $\varepsilon$ around $i$'s *private belief*.
   - $\mathcal{N}(i)$: all network neighbors of $i$.
   $$\alpha^{\text{ep}}_{j \to i}(t) = \frac{v^{\text{ep}}_{j \to i}}{\sum_{k \in \mathcal{A}_i(t)} v^{\text{ep}}_{k \to i}} \quad (j \in \mathcal{A}_i(t)), \qquad \alpha^{\text{norm}}_{j \to i} = \frac{v^{\text{norm}}_{j \to i}}{\sum_{k \in \mathcal{N}(i)} v^{\text{norm}}_{k \to i}} \quad (j \in \mathcal{N}(i)).$$
3. **Why it exists:** Ensures that epistemic influence acts only over neighbors the receiver finds plausible ($\mathcal{A}_i(t)$), whereas normative pressure reflects the *entire* local social environment ($\mathcal{N}(i)$)—including neighbors you privately disagree with! Note also why receiver-only traits cancel out if placed inside $v_{j \to i}$: any factor depending only on $i$ factors out of numerator and denominator, which is why receiver susceptibility $\chi_i$ scales $\lambda_{\text{soc}}$ instead.
4. **Numerical example:** Suppose agent $i$ has 3 neighbors $\{1, 2, 3\}$ with public expressions $(0.25, 0.35, 0.90)$, $b_i(t) = 0.30$, $\varepsilon = 0.20$. Let $v^{\text{ep}} = (20.0, 5.0, 10.0)$ and $v^{\text{norm}} = (2.0, 2.0, 6.0)$.
5. **Step-by-step calculation:**
   - Check attention filter: $|0.25 - 0.30| = 0.05 \le 0.20$ (in $\mathcal{A}_i$), $|0.35 - 0.30| = 0.05 \le 0.20$ (in $\mathcal{A}_i$), $|0.90 - 0.30| = 0.60 > 0.20$ (excluded!). So $\mathcal{A}_i(t) = \{1, 2\}$.
   - Epistemic weights: denominator $= 20.0 + 5.0 = 25.0$. Thus $\alpha^{\text{ep}}_{1 \to i} = 20/25 = 0.80$, $\alpha^{\text{ep}}_{2 \to i} = 5/25 = 0.20$.
   - Epistemic neighbor mean: $\bar{e}_i^{\text{att}}(t) = 0.80(0.25) + 0.20(0.35) = 0.20 + 0.07 = 0.27$.
   - Normative weights (over all $\mathcal{N}(i) = \{1, 2, 3\}$): denominator $= 2.0 + 2.0 + 6.0 = 10.0$. Thus $\alpha^{\text{norm}}_{1 \to i} = 0.20$, $\alpha^{\text{norm}}_{2 \to i} = 0.20$, $\alpha^{\text{norm}}_{3 \to i} = 0.60$.
   - Normative neighbor mean: $\bar{e}_i^{\text{norm}}(t) = 0.20(0.25) + 0.20(0.35) + 0.60(0.90) = 0.05 + 0.07 + 0.54 = 0.66$.
6. **Effect of changing a parameter:** Widening $\varepsilon$ allows neighbor $3$ into $\mathcal{A}_i(t)$, pulling $\bar{e}_i^{\text{att}}$ up toward $e_3$. Making $\beta^{\text{ep}}$ larger concentrates $\alpha^{\text{ep}}$ onto the single highest-scoring neighbor in $\mathcal{A}_i(t)$.
7. **Assumptions:** Assumes attention is binary (in or out of $\mathcal{A}_i$ based on $|e_j - b_i| \le \varepsilon$) and strictly respects non-observability by filtering on public $e_j(t)$ rather than private $b_j(t)$.
8. **Alternatives:** Smooth Gaussian attention kernel $\exp(-(e_j - b_i)^2 / (2\varepsilon^2))$ instead of a hard cutoff at $\varepsilon$.
9. **Exact code location:** `src/hidden_dissent/agent.py`, method `OpinionAgent.compute_next_state`, lines `191–207` (epistemic) and lines `239–256` (normative).

---

### Equation 5: Decoupled Signal Diffusion and Aggregation

1. **Plain-English idea:** External evidence about the underlying true state $v_{\text{true}}$ enters selected seed agents and hops across social ties. We separate four distinct questions that used to be tangled together: (a) how noisy is the message? (b) how credible is the sender? (c) does the tie pass the message along? (d) how much weight does the receiver put on it?
2. **Symbols:**
   - $\sigma_{\text{noise}} = \sigma_{\text{sig}} (1 - a_{\text{info}})$: noise standard deviation of a new signal at a seed node.
   - $s_u = \operatorname{clip}(v_{\text{true}} + \xi_u, 0, 1)$, $\xi_u \sim \mathcal{N}(0, \sigma_{\text{noise}}^2)$: signal value created at seed $u$.
   - $\kappa_j = (1 - \phi_X)\,\kappa_0 + \phi_X\, X_j$: source credibility of relayer $j$ (seed receipt uses $r_{\text{seed}} = \kappa_0$).
   - $p^{\text{tx}}_{j \to i} = \operatorname{clip}\!\big(p_{\text{tx}} (1 + \theta_R (2 R_{ij} - 1)), 0, 1\big)$: edge forwarding probability along $(j \to i)$.
   - $r_{\text{next}} = \delta_{\text{hop}}^{h+1}\,\big((1 - \omega_T)\,\kappa_j + \omega_T\, T_{ij}\big)$: acceptance weight of the signal after $h+1$ hops.
   - $\bar{r}_i(t) = \max_{(s,r)\in\mathcal{S}_i^+(t)} r$, $\bar{s}_i(t) = \frac{\sum r s}{\sum r}$, $w_{\text{info}, i}(t) = \lambda_{\text{info}}\,\bar{r}_i(t)$: receiver $i$'s aggregated signal summary.
3. **Why it exists:** Distinguishes *inaccurate information* ($a_{\text{info}}$ low) from an *untrusted sender* ($T_{ij}$ low) or a *weak social bridge* ($R_{ij}$ low with $\theta_R \neq 0$), without double-counting experience or trust. Using best-weight relaxation ensures a trusted 2-hop path is not blocked by an untrusted 1-hop path.
4. **Numerical example:** Let $v_{\text{true}} = 0.15$, $\sigma_{\text{sig}} = 0.35$, $a_{\text{info}} = 0.85$, $\kappa_0 = 0.85$, $\phi_X = 0.50$, $X_j = 0.90$, $\omega_T = 0.50$, $T_{ij} = 0.20$, $p_{\text{tx}} = 0.70$, $\theta_R = 0.60$, $R_{ij} = 0.15$, $\delta_{\text{hop}} = 0.85$, and hop $h = 0$ (so $h+1 = 1$). Suppose agent $i$ receives one signal with $s = 0.18$ and $\lambda_{\text{info}} = 0.60$.
5. **Step-by-step calculation:**
   - Noise scale: $\sigma_{\text{noise}} = 0.35 \times (1 - 0.85) = 0.35 \times 0.15 = 0.0525$.
   - Source credibility of relayer $j$: $\kappa_j = 0.50(0.85) + 0.50(0.90) = 0.425 + 0.450 = 0.875$.
   - Transmission probability across the weak tie ($R_{ij}=0.15$): $2R_{ij}-1 = 0.30 - 1 = -0.70$, so $p^{\text{tx}}_{j \to i} = 0.70 \times (1 + 0.60(-0.70)) = 0.70 \times 0.58 = 0.406$.
   - Acceptance weight if transmitted: $r_{\text{next}} = 0.85^1 \times (0.50(0.875) + 0.50(0.20)) = 0.85 \times (0.4375 + 0.1000) = 0.85 \times 0.5375 = 0.456875$.
   - Aggregation at $i$ (single packet): $\bar{r}_i = 0.456875$, $\bar{s}_i = 0.18$, and $w_{\text{info}, i} = 0.60 \times 0.456875 = 0.274125$.
6. **Effect of changing a parameter:** Raising $\omega_T \to 1$ makes evidence acceptance depend purely on interpersonal trust $T_{ij}$, so low-trust populations ignore even highly accurate evidence ($a_{\text{info}} = 0.90$). Setting $\theta_R = -0.60$ gives weak ties ($R_{ij} = 0.15$) a higher transmission chance than strong ties, operationalising weak-tie bridging.
7. **Assumptions:** Assumes signals are unbiased draws around $v_{\text{true}}$ (no systematic propaganda bias in $s_u$), and that multiple signals arriving in the same step are combined via weighted arithmetic mean with weight determined by the single most trusted/credible delivery ($\max r$).
8. **Alternatives:** Independent multi-signal Bayesian updating where receiving 5 independent signals increases total $w_{\text{info}}$ additively rather than taking $\max r$.
9. **Exact code location:** Diffusion in `src/hidden_dissent/model.py`, method `_diffuse_signals`, lines `411–482`; receiver aggregation in `src/hidden_dissent/agent.py`, method `_aggregate_signals`, lines `140–151`.

---

### Equation 6: Private Belief Update (`convex_fj` and `weighted_logit_pooling`)

1. **Plain-English idea:** Each step, agent $i$ updates its private belief by balancing up to four pulls: its stubborn initial belief, its current belief, what plausible neighbors are saying publicly, and any external evidence received that step.
2. **Symbols:**
   - $w_{\text{anchor}} = \lambda_{\text{anchor}}$, $w_{\text{self}} = 1 - \lambda_{\text{anchor}}$.
   - $w_{\text{soc}, i}(t) = \chi_i\,\lambda_{\text{soc}}\,\mathbb{I}[\mathcal{A}_i(t) \neq \emptyset]$ ($\mathbb{I}[\cdot] = 1$ if $\mathcal{A}_i(t)$ is non-empty, else $0$).
   - $w_{\text{info}, i}(t) = \lambda_{\text{info}}\,\bar{r}_i(t)$.
   - $W_i(t) = w_{\text{anchor}} + w_{\text{self}} + w_{\text{soc}, i}(t) + w_{\text{info}, i}(t) \ge 1$.
   - **Rule A (`convex_fj`, default):**
     $$b_i^{\text{det}}(t+1) = \frac{w_{\text{anchor}} b_i(0) + w_{\text{self}} b_i(t) + w_{\text{soc}, i}(t)\bar{e}_i^{\text{att}}(t) + w_{\text{info}, i}(t)\bar{s}_i(t)}{W_i(t)}.$$
   - **Rule B (`weighted_logit_pooling`):**
     $$\operatorname{logit}_\delta(p) = \ln\!\left(\frac{\operatorname{clip}(p, \delta, 1-\delta)}{1 - \operatorname{clip}(p, \delta, 1-\delta)}\right), \qquad b_i^{\text{det}}(t+1) = \sigma\!\left(\frac{\sum_{k \in \{\text{anchor, self, soc, info}\}} w_k\,\operatorname{logit}_\delta(x_k)}{W_i(t)}\right),$$
     omitting terms with $w_k = 0$ (short-circuiting) so unused terms never contribute.
   - **Cognitive noise:** $b_i(t+1) = \operatorname{clip}\!\left(b_i^{\text{det}}(t+1) + \nu_{i,t},\; 0,\; 1\right)$, with $\nu_{i,t} \sim \mathcal{N}(0, \sigma_{\text{belief}}^2)$.
3. **Why it exists:** Extends the classical Friedkin–Johnsen anchored opinion model (where $\lambda_{\text{anchor}} > 0$ prevents total consensus unless anchors agree) with bounded confidence and incoming evidence. `weighted_logit_pooling` tests whether pooling in log-odds space (bounded away from $0$ and $1$ by $\delta = 10^{-4}$) changes qualitative conclusions.
4. **Numerical example:** Let $b_i(0) = 0.30$, $b_i(t) = 0.30$, $\lambda_{\text{anchor}} = 0.25$, $\chi_i = 1.0$, $\lambda_{\text{soc}} = 0.35$, $\bar{e}_i^{\text{att}}(t) = 0.50$, $w_{\text{info}, i}(t) = 0.51$, $\bar{s}_i(t) = 0.15$, and $\sigma_{\text{belief}} = 0.0$.
5. **Step-by-step calculation (`convex_fj`):**
   - Weights: $w_{\text{anchor}} = 0.25$, $w_{\text{self}} = 0.75$, $w_{\text{soc}} = 0.35$, $w_{\text{info}} = 0.51$.
   - Total weight: $W_i = 0.25 + 0.75 + 0.35 + 0.51 = 1.86$.
   - Numerator: $0.25(0.30) + 0.75(0.30) + 0.35(0.50) + 0.51(0.15) = 0.075 + 0.225 + 0.175 + 0.0765 = 0.5515$.
   - Result: $b_i(t+1) = 0.5515 / 1.86 \approx 0.2965$.
   - **Under `weighted_logit_pooling`:** $\operatorname{logit}(0.30) = \ln(0.3/0.7) \approx -0.8473$, $\operatorname{logit}(0.50) = 0.0$, $\operatorname{logit}(0.15) = \ln(0.15/0.85) \approx -1.7346$. Weighted log-odds $= (1.0(-0.8473) + 0.35(0.0) + 0.51(-1.7346)) / 1.86 = -1.7319 / 1.86 \approx -0.9312$. Then $\sigma(-0.9312) = 1 / (1 + e^{0.9312}) \approx 0.2827$ (pulled slightly stronger toward extreme evidence $0.15$ than the linear rule).
6. **Effect of changing a parameter:** Raising $\lambda_{\text{anchor}}$ pulls beliefs back toward $b_i(0)$, limiting total belief shift; raising $\chi_i$ or $\lambda_{\text{soc}}$ increases conformity to plausible neighbors' public statements.
7. **Assumptions:** Assumes agents cannot invert neighbors' conformity distortion—they treat $e_j(t)$ at face value when $|e_j(t) - b_i(t)| \le \varepsilon$. `weighted_logit_pooling` is an algebraic pooling rule, *not* a formal Bayesian posterior (there is no likelihood function $P(s \mid \theta)$).
8. **Alternatives:** Exact Beta-Bernoulli or Gaussian Bayesian updating with an explicit generative likelihood model.
9. **Exact code location:** `src/hidden_dissent/agent.py`, helpers `_logit_delta` and `_expit` (lines `20–31`) and `OpinionAgent.compute_next_state` (lines `208–236`).

---

### Equation 7: Slope-Matched Nonlinear Norm Salience $g_\gamma(m)$ (Hill and Logistic Modes)

1. **Plain-English idea:** People rarely respond linearly to how common a public opinion is: if only 15% of peers endorse a view, it feels marginal; if 85% endorse it, it feels like an overwhelming social norm. $g_\gamma(m)$ bends the average neighbor expression $m \in [0, 1]$ into an S-curve between $0$ and $1$. To compare two alternative S-curves fairly without confounding functional form with steepness, both `"hill"` and `"logistic"` are **mathematically slope-matched** at the midpoint $m = 0.5$ so that $g_\gamma'(0.5) = \gamma$ for all $\gamma \ge 1.0$, while preserving identical boundary values $g_\gamma(0) = 0$, $g_\gamma(1) = 1$, odd symmetry $g_\gamma(1-m) = 1 - g_\gamma(m)$, and exact linearity $g_1(m) = m$ at $\gamma = 1.0$.
2. **Symbols and Exact Slope-Matching Derivation:**
   - $m = \bar{e}_i^{\text{norm}}(t) \in [0, 1]$: normative weighted average of neighbors' public expressions.
   - $\gamma \ge 1.0$: matched midpoint slope parameter (`norm_nonlinearity`), equal to $g_\gamma'(0.5)$.
   - **Hill mode (`norm_salience_mode="hill"`, default):**
     $$g_\gamma^{\text{Hill}}(m) = \frac{m^\gamma}{m^\gamma + (1 - m)^\gamma}, \qquad g_1^{\text{Hill}}(m) = m.$$
     Differentiating gives
     $$\frac{d}{dm} g_\gamma^{\text{Hill}}(m) = \frac{\gamma\, m^{\gamma - 1}(1 - m)^{\gamma - 1}}{\big(m^\gamma + (1 - m)^\gamma\big)^2} \implies \left.\frac{d}{dm} g_\gamma^{\text{Hill}}(m)\right|_{m=0.5} = \gamma.$$
   - **Slope-matched boundary-normalised logistic mode (`norm_salience_mode="logistic"`):**
     $$g_\gamma^{\text{Log}}(m) = \begin{cases} m & \text{if } \gamma = 1.0, \\ \dfrac{\sigma(\kappa^*(\gamma)(m - 0.5)) - \sigma(-0.5\kappa^*(\gamma))}{\sigma(0.5\kappa^*(\gamma)) - \sigma(-0.5\kappa^*(\gamma))} & \text{if } \gamma > 1.0. \end{cases}$$
     Using $\sigma'(0) = \tfrac{1}{4}$ and $\sigma(0.5\kappa) - \sigma(-0.5\kappa) = \tanh(\kappa/4)$, the midpoint derivative is
     $$\left.\frac{d}{dm} g^{\text{Log}}_\kappa(m)\right|_{m=0.5} = \frac{\kappa / 4}{\tanh(\kappa / 4)}.$$
     Matching $g_\gamma^{\text{Log}'}(0.5) = g_\gamma^{\text{Hill}'}(0.5) = \gamma$ yields the unique matching parameter $\kappa^*(\gamma) = 4u^*$ solving $u^* / \tanh(u^*) = \gamma$ (with $\kappa^*(1.0) \to 0^+$, recovering $g_1^{\text{Log}}(m) = m$):
     | $\gamma = g'(0.5)$ | $1.0$ | $1.5$ | $2.0$ | $3.0$ | $4.0$ | $6.0$ | $8.0$ |
     |---|---:|---:|---:|---:|---:|---:|---:|
     | $\kappa^*(\gamma)$ | $0$ (linear) | $5.5380$ | $7.6601$ | $11.9389$ | $15.9893$ | $23.9997$ | $32.0000$ |
     *(Note: an earlier version used $\kappa = 2\gamma$, which gave only half the midpoint slope at $\gamma=4$ and therefore confounded steepness with functional form.)*
3. **Why it exists:** Captures threshold-like social reinforcement (Granovetter, 1978; Kuran, 1995) while allowing a rigorously controlled test of whether hysteresis and collective transitions depend on the Hill algebraic form or only on the local slope $\gamma$ around $0.5$.
4. **Numerical example:** Evaluate $g_\gamma(0.75)$ at $\gamma = 4.0$ for Hill vs. slope-matched logistic ($\kappa^*(4.0) \approx 15.9893$).
5. **Step-by-step calculation:**
   - **Hill:** $0.75^4 = 0.31640625$, $0.25^4 = 0.00390625$. Ratio $= 81 / 82 \approx 0.9878$.
   - **Slope-matched logistic ($\kappa^* \approx 15.9893$):** $\sigma(-7.99465) \approx 0.000337$, $\sigma(+7.99465) \approx 0.999663$, denominator $\approx 0.999326$. At $m = 0.75$: $\sigma(15.9893 \times 0.25) = \sigma(3.9973) \approx 0.981966$. Normalised value $= (0.981966 - 0.000337) / 0.999326 \approx 0.9823$.
   - Once slope-matched, the two curves agree closely across $[0, 1]$ ($0.9878$ vs. $0.9823$ at $m = 0.75$), differing mainly in boundary derivatives (Hill has zero slope at $m \in \{0, 1\}$ for $\gamma > 1$, whereas normalised logistic retains small positive endpoint slope).
6. **Effect of changing a parameter:** Increasing $\gamma$ steepens both S-curves identically at $m = 0.5$. At $\gamma = 1$, both Hill and slope-matched logistic reduce identically to $g_1(m) = m$ (zero hysteresis).
7. **Assumptions:** Assumes social norms pull symmetrically around $m = 0.5$ and that $\gamma$ is a stylized global steepness parameter rather than a measured psychological constant.
8. **Alternatives:** Asymmetric threshold curves (inflection point $\neq 0.5$) or piecewise-linear thresholds.
9. **Exact code location:** `src/hidden_dissent/metrics.py`, functions `slope_matched_logistic_kappa` and `norm_salience`.

---

### Equation 8: Public Expression Update $e_i(t+1)$

1. **Plain-English idea:** When deciding what to say aloud, agent $i$ compromises between its new private belief $b_i(t+1)$ (authenticity) and the perceived neighborhood norm $g_\gamma(\bar{e}_i^{\text{norm}}(t))$ (social conformity), weighted by the personal cost of dissenting $c_i(t)$.
2. **Symbols:**
   - $b_i(t+1) \in [0, 1]$: updated private belief of agent $i$.
   - $\bar{e}_i^{\text{norm}}(t) = \sum_{j \in \mathcal{N}(i)} \alpha^{\text{norm}}_{j \to i}\, e_j(t)$: normative weighted average of neighbors' current expressions.
   - $c_i(t) \ge 0$: agent $i$'s dissent cost (`dissent_cost`).
   $$e_i(t+1) = \begin{cases} b_i(t+1) & \text{if } \mathcal{N}(i) = \emptyset, \\ \operatorname{clip}\!\left(\dfrac{b_i(t+1) + c_i(t)\,g_\gamma(\bar{e}_i^{\text{norm}}(t))}{1 + c_i(t)},\; 0,\; 1\right) & \text{otherwise.} \end{cases}$$
3. **Why it exists:** Directly operationalises Kuran's preference falsification tradeoff: minimizing the quadratic disutility $(e - b_i)^2 + c_i\,(e - g_\gamma(\bar{e}_i^{\text{norm}}))^2$ yields this exact weighted average!
4. **Numerical example:** Let $b_i(t+1) = 0.25$, $\bar{e}_i^{\text{norm}}(t) = 0.75$, $\gamma = 4.0$ (Hill, so $g_4(0.75) \approx 0.9878$), and $c_i = 2.5$.
5. **Step-by-step calculation:**
   - Numerator: $0.25 + 2.5 \times 0.9878 = 0.25 + 2.4695 = 2.7195$.
   - Denominator: $1 + 2.5 = 3.5$.
   - Public expression: $e_i(t+1) = 2.7195 / 3.5 \approx 0.7770$.
   - Even though agent $i$ privately believes $0.25$ (skeptical), it publicly states $0.777$ (strong endorsement), creating a falsification gap of $|0.777 - 0.25| = 0.527$.
6. **Effect of changing a parameter:** When $c_i = 0$, $e_i(t+1) = b_i(t+1)$ (perfect honesty). When $c_i$ is large (e.g., $c_i = 3.0$), $75\%$ of weight goes to the perceived norm and only $25\%$ to private belief.
7. **Assumptions:** Assumes myopic best-response to current neighbor expressions (no forward-looking strategic calculation) and equal cost for deviating upward vs. downward from the norm.
8. **Alternatives:** Binary choice $e_i \in \{0, 1\}$ with a step threshold, or asymmetric penalties where expressing dissent is punished only below the majority stance.
9. **Exact code location:** `src/hidden_dissent/agent.py`, method `OpinionAgent.compute_next_state`, lines `238–267`.

---

### Equation 9: Key Outcome Metrics

1. **Plain-English idea:** To summarize a whole population of $N$ agents at step $t$ without conflating spread with polarization or concentration-around-$0.5$ with consensus, we compute targeted summary statistics.
2. **Symbols and Formulas:** Let $b_i = b_i(t)$ and $e_i = e_i(t)$.
   - **Mean Falsification Gap:** $G_t = \frac{1}{N}\sum_{i=1}^N |e_i - b_i|$ (average private–public hypocrisy per agent).
   - **Signed Falsification Bias:** $\bar{e}_t - \bar{b}_t$ (net direction of public distortion).
   - **Private & Public Dispersion:** $\operatorname{Std}(b) = \sqrt{\frac{1}{N}\sum (b_i - \bar{b})^2}$ and $\operatorname{Std}(e)$ (spread, *not* necessarily two opposing camps).
   - **Private Bipolarity:** Let $f_- = \frac{1}{N}\sum \mathbb{I}[b_i < 0.5]$, $f_+ = 1 - f_-$, and $\mu_-, \mu_+$ be the means on each side of $0.5$. Then:
     $$B_t = \begin{cases} 4\, f_- f_+\, (\mu_+ - \mu_-)^2 & \text{if } f_- > 0 \text{ and } f_+ > 0, \\ 0 & \text{otherwise.} \end{cases}$$
     $B_t \in [0, 1]$ reaches $1$ only when the population is split $50/50$ at the extreme poles $0$ and $1$.
   - **Public Expression Concentration:** $K_t = \max\!\big(0,\; 1 - 4\operatorname{Var}(e)\big) \in [0, 1]$ (high whenever public expressions cluster tightly around *any* value, including neutral $0.50$).
   - **Directional Agreement:** $D_t = \frac{1}{N}\sum_{i=1}^N \mathbb{I}[\operatorname{sgn}_0(b_i - 0.5) = \operatorname{sgn}_0(e_i - 0.5)]$, where $\operatorname{sgn}_0(x) = +1$ if $x \ge 0$ else $-1$.
   - **Hidden Dissent Fraction at threshold $\tau$:** With majority direction $m_\tau = \operatorname{sgn}_0(\bar{e} - \tau)$:
     $$H_t(\tau) = \frac{1}{N}\sum_{i=1}^N \mathbb{I}\!\big[\operatorname{sgn}_0(b_i - \tau) \neq m_\tau \;\land\; \operatorname{sgn}_0(e_i - \tau) = m_\tau\big] \qquad (\text{default } \tau = 0.50).$$
   - **Mean Belief Shift & Community Belief Gap:** $\Delta b_t = \frac{1}{N}\sum_{i=1}^N |b_i(t) - b_i(0)|$, and $\Delta_{\text{blk}, t} = |\bar{b}_{\text{blk}=0}(t) - \bar{b}_{\text{blk}=1}(t)|$.
   - **Belief Estimation Error (`belief_mae`, `belief_rmse`):** When external signals about `true_state` ($v_{\text{true}}$) are active (`signal_rate > 0` and `info_weight > 0`), private beliefs $b_i(t)$ represent estimates of the underlying objective state $v_{\text{true}}$, and accuracy is measured by:
     $$\mathrm{MAE}_t = \frac{1}{N}\sum_{i=1}^N |b_i(t) - v_{\text{true}}|, \qquad \mathrm{RMSE}_t = \sqrt{\frac{1}{N}\sum_{i=1}^N (b_i(t) - v_{\text{true}})^2}.$$
     In zero-signal scenarios (`signal_rate = 0` or `info_weight = 0`, such as `social_influence` and `conformity_dissent`), $v_{\text{true}}$ never enters the dynamics, so private beliefs represent subjective attitudes and `compute_model_metrics` returns `NaN` for `belief_mae` and `belief_rmse` so downstream summaries do not interpret them as estimation error.
   - **Hysteresis Area & Sarle's Bimodality Coefficient:**
     $$\Delta_{\text{hyst}} = \int_{c_{\min}}^{c_{\max}} \left|\bar{e}_{\text{high}}(c) - \bar{e}_{\text{low}}(c)\right| dc, \qquad \mathrm{BC} = \frac{g_1^2 + 1}{g_2 + 3}$$
     where $g_1$ is sample skewness and $g_2$ is excess kurtosis (Pearson $ddof=0$).
3. **Why they exist:** Replaces vague terms (`consensus_index`, `private_polarization`) with mathematically honest metrics: `public_expression_concentration` warns that tight clustering at $0.5$ is not endorsement, `private_bipolarity` separates true two-camp opposition from uniform variance, and `compute_hidden_dissent_at_threshold` tests whether $H_t$ depends heavily on $\tau = 0.50$.
4. **Numerical example:** Consider $N = 4$ agents with $b = (0.20, 0.30, 0.80, 0.90)$ and $e = (0.70, 0.70, 0.80, 0.80)$, and threshold $\tau = 0.50$.
5. **Step-by-step calculation:**
   - Means: $\bar{b} = 0.55$, $\bar{e} = 0.75$.
   - Falsification gap: $(|0.50| + |0.40| + |0.00| + |-0.10|) / 4 = 1.00 / 4 = 0.25$.
   - Public variance: deviations from $0.75$ are $(-0.05, -0.05, +0.05, +0.05)$, so $\operatorname{Var}(e) = 0.0025$. Concentration $K_t = 1 - 4(0.0025) = 0.99$.
   - Private bipolarity: $f_- = 0.50$, $f_+ = 0.50$, $\mu_- = 0.25$, $\mu_+ = 0.85$. Thus $B_t = 4(0.50)(0.50)(0.85 - 0.25)^2 = 1.0 \times 0.36 = 0.36$.
   - Hidden dissent at $\tau = 0.50$: $\bar{e} = 0.75 \ge 0.50 \implies m_{0.50} = +1$. Agents 0 and 1 have $b_i < 0.50$ (oppose) and $e_i \ge 0.50$ (comply), so $H_t(0.50) = 2/4 = 0.50$.
6. **Effect of changing a parameter:** Raising threshold $\tau$ from $0.50$ to $0.65$ reclassifies agents with $b_i \in [0.50, 0.65)$ as private dissenters when public expression is above $0.65$, increasing $H_t(\tau)$.
7. **Assumptions:** Hidden dissent and bipolarity split stances around a reference boundary ($0.50$ or $\tau$); continuous outcomes near $0.50$ can switch classification sharply across $\tau$.
8. **Alternatives:** Continuous signed dissonance $(e_i - b_i)\operatorname{sgn}_0(\bar{e} - 0.5)$ without hard thresholding, or Wasserstein/Earth-Mover distance between the distributions of $b$ and $e$.
9. **Exact code location:** `src/hidden_dissent/metrics.py`: `compute_hidden_dissent_at_threshold` (lines `55–69`), `compute_model_metrics` (lines `72–150`), `bimodality_coefficient` (lines `153–169`), `hysteresis_area` (lines `172–186`), `cascade_jump_stats` (lines `189–203`); and `src/hidden_dissent/network.py`: `network_segregation_assortativity` (lines `394–404`).
