# Conceptual Learning Guide & Active-Learning Sessions

This guide builds the ideas behind *Hidden Dissent, Visible Consensus* from the ground up. It is written for a second-year Data Science and Business Analytics undergraduate who is comfortable with probability, linear models, basic optimization, and Python, and wants to understand how those familiar tools connect to complex adaptive systems.

In standard data analytics courses, you usually estimate a relationship from observed data—predicting a customer's churn or an employee's survey score from features you can measure. The puzzle at the heart of this project is what happens when **the most important variable is systematically hidden from the people inside the system**, and when individual choices feed back into the very environment everyone else is reacting to.

---

## Part 1: First-Principles Conceptual Guide

### 1. Complex Systems and Emergence

In an ordinary business-analytics model, aggregate outcomes are often close to the sum or average of individual outcomes. If 60% of sampled customers prefer Product A and each buys independently, total market share hovers near 60%. You can scale up from the average person to the population without surprises.

A **complex system** breaks that clean scaling. When individuals interact repeatedly on a network and condition their behavior on what neighbors say or do, macro-level patterns can emerge that no single person intended or even recognizes. That macro behavior is **emergence**: a population-level property—such as an apparently unanimous consensus, a sudden protest cascade, or entrenched polarization—that cannot be inferred simply by averaging isolated individuals.

In our model (`HiddenDissentModel` in `src/hidden_dissent/model.py`), every agent has two distinct numbers in $[0, 1]$:
- **Private belief** $b_i(t)$: what the agent actually thinks ($0 =$ reject, $1 =$ endorse).
- **Public expression** $e_i(t)$: what the agent says out loud to network neighbors.

Because agents react to neighbors' $e_j(t)$ while keeping $b_i(t)$ private, the population can lock into a public consensus around $0.85$ even when the mean private belief is $0.32$ (as in the `conformity_dissent` scenario). If you only observed the public average $\bar{e}(t)$, you would conclude the group strongly supports the norm. In reality, the consensus is hollow.

---

### 2. Social Influence vs. Preference Falsification

Why do people's outward statements match or diverge from their inward views? Two distinct mechanisms operate at the same time:

1. **Social influence (informational and persuasive):** When you hear peers argue for a position, your *private belief* $b_i(t)$ can genuinely shift. In linear influence models like DeGroot (1974) and Friedkin & Johnsen (1990), persuasion is modeled as a weighted average of your own position and your neighbors' positions. Crucially, those classic models assume $e_i(t) = b_i(t)$: people say what they believe, and change their minds through conversation.
2. **Preference falsification (reputational conformity):** As Timur Kuran (1989, 1995) and Solomon Asch (1951) showed, speaking against a perceived majority can carry social, professional, or political costs. An agent may leave its private belief $b_i(t)$ unchanged—or even become more skeptical—while shifting its public expression $e_i(t)$ toward the local norm to avoid reputational sanction.

Our model captures that distinction with a clean optimization trade-off (`OpinionAgent.compute_next_state` in `src/hidden_dissent/agent.py`). After updating $b_i(t+1)$, each connected agent chooses $e \in [0, 1]$ to maximize:

$$U_i(e) = -\frac{1}{2}\big(e - b_i(t+1)\big)^2 - \frac{c_i(t)}{2}\Big(e - g_\gamma\big(\bar{e}_i^{\text{norm}}(t)\big)\Big)^2.$$

If you have taken introductory calculus or analytics optimization, recognize this immediately: it is a convex quadratic loss function trading off **integrity error** (the squared gap between what you say and what you believe) against **conformity penalty** (weighted by dissent cost $c_i(t)$). Taking the derivative with respect to $e$ and setting it to zero gives a closed-form weighted average:

$$e_i(t+1) = \frac{b_i(t+1) + c_i(t)\,g_\gamma\big(\bar{e}_i^{\text{norm}}(t)\big)}{1 + c_i(t)}.$$

When $c_i(t) = 0$, the penalty disappears and $e_i(t+1) = b_i(t+1)$ identically. When $c_i(t) = 3.0$, the agent places three times as much weight on the perceived neighborhood norm $g_\gamma(\bar{e}_i^{\text{norm}}(t))$ as on its own private belief.

---

### 3. Bounded Confidence and Selective Attention

Even when you want to learn from others, you rarely weigh every voice equally. **Bounded confidence** (Deffuant et al., 2000; Hegselmann & Krause, 2002) formalizes selective listening: you only absorb persuasive influence from neighbors whose expressed stance falls within a tolerance radius $\varepsilon$ of your current private belief:

$$\mathcal{A}_i(t) = \big\{ j \in \mathcal{N}(i) : |e_j(t) - b_i(t)| \le \varepsilon \big\}.$$

Notice an important asymmetry built into `agent.py` (lines 94–166):
- **Private persuasion** uses the filtered attention set $\mathcal{A}_i(t)$. If a neighbor's public slogan $e_j(t) = 0.90$ is far from your private belief $b_i(t) = 0.30$ and $\varepsilon = 0.35$, you privately tune out that neighbor's argument.
- **Public conformity** uses your **entire** visible neighborhood $\mathcal{N}(i)$. Tuning out an extreme colleague in your own head does not shield you from reputational pressure if the whole group around you is cheering for $0.90$.

That split explains why **pluralistic ignorance** can survive even when agents are privately skeptical: private disbelief is protected by $\varepsilon$ and anchoring $\lambda_{\text{anchor}}$, while public compliance is enforced by all visible neighbors in $\mathcal{N}(i)$.

---

### 4. Network Topology, Homophily, and Unequal Visibility

In tabular analytics, rows are usually treated as independent observations. In a social system, *who is connected to whom* changes both how fast evidence travels and whether local dissent can survive. Our model implements four graph structures in `src/hidden_dissent/network.py`:

- **Erdős–Rényi (`erdos_renyi`):** Every pair of nodes connects with uniform probability $p$. There is low clustering and no structural hubs.
- **Watts–Strogatz (`watts_strogatz`):** A ring lattice with a small fraction `rewire_prob` of random shortcuts. It combines **high local clustering** (tightly knit peer neighborhoods) with **short global path lengths** (fast traversal across shortcuts).
- **Barabási–Albert (`barabasi_albert`):** Preferential attachment creates a heavy-tailed degree distribution where a few **hubs** have many connections and most nodes have few.
- **Homophilic Stochastic Block Model (`homophilic_sbm`):** Nodes are split into two balanced blocks (`block` $0$ and `block` $1$), and homophily $h \in [0, 1]$ shifts ties inward via $p_{\text{out}} = p_{\text{avg}}(1 - h)$ and $p_{\text{in}} = \min(1, p_{\text{avg}}(1 + h))$. Why does our parameterization scale $(1 - h)$ and $(1 + h)$ symmetrically? Because keeping average degree near $k$ ensures that when we vary $h$, we isolate **segregation** rather than accidentally changing network density.

Finally, visibility is not always equal. The `influence_mode` option (`"uniform"`, `"degree"`, `"lognormal"`) assigns positive weights $w_i$ that enter both $\bar{e}_i^{\text{att}}(t)$ and $\bar{e}_i^{\text{norm}}(t)$. A high-weight node shapes both what neighbors find persuasive (if within $\varepsilon$) and what the neighborhood norm looks like.

---

### 5. Nonlinearity, Bistability, and Hysteresis

If you remember one mathematical lesson from this project, make it the difference between $\gamma = 1$ and $\gamma > 1$ in the norm-salience function `norm_salience` (`src/hidden_dissent/metrics.py`):

$$g_\gamma(m) = \frac{m^\gamma}{m^\gamma + (1 - m)^\gamma} \quad (0 < m < 1).$$

When $\gamma = 1$, $g_1(m) = m$ is just a straight line. Plugging $g_1(m) = m$ into the public expression update in a homogeneous group where everyone holds constant private belief $b$ gives steady state $e^* = \frac{b + c e^*}{1 + c}$, which simplifies to $(1 + c)e^* = b + c e^*$, leaving **$e^* = b$ as the unique fixed point** regardless of how large $c$ is! Linear conformity slows down relaxation toward $b$, but it cannot sustain long-run pluralistic ignorance on its own.

When $\gamma > 1$ (our default is $\gamma = 4.0$), $g_\gamma(m)$ becomes an **S-shaped (sigmoidal) curve**: majorities above $0.5$ look more unanimous than they are ($g_4(0.75) \approx 0.988$), and minorities below $0.5$ look weaker than they are ($g_4(0.25) \approx 0.012$). Now the fixed-point equation $e^* = \frac{b + c\,g_\gamma(e^*)}{1 + c}$ can have **three solutions** when $c$ is sufficiently large:
- Two **stable equilibria**: one low-expression equilibrium near $b$ and one high-expression equilibrium near $1$ (pluralistic ignorance).
- One **unstable tipping threshold** between them.

That dual stability is called **bistability**, and it produces **hysteresis**: the final state of the system depends on its history. If the population starts with high public expression ($e_0 = 0.90$) despite private skepticism ($b_0 = 0.32$), it stays stuck on the upper branch until $c$ drops below a critical fold threshold—or enough counter-evidence diffuses through the network—at which point the system snaps rapidly down to the lower branch. Once it collapses, raising $c$ modestly back up does *not* restore the old consensus. You have to push far past the original threshold to reverse the shift.

---

## Part 2: Five Structured Active-Learning Sessions (45–60 Minutes Each)

Each session below is designed as a self-contained 45–60 minute lab. **Do not skip the prediction step**: writing down what you expect *before* running the code is the fastest way to catch faulty intuition.

### Session 1: Separating Private Truth from Public Consensus (45–50 min)

**Learning Goal:** Observe how identical private beliefs produce completely different macro dynamics depending on `dissent_cost` and `norm_nonlinearity`, and verify the privacy invariant empirically.

1. **Setup & Interactive Exploration (15 min):**
   Launch the Solara dashboard from the repository root:
   ```bash
   solara run src/hidden_dissent/viz.py
   ```
   Select the `conformity_dissent` scenario preset. Notice the red banner on the top-right diagnostic panel: *"Observer Diagnostic Only — Private Beliefs Are Unobservable to Agents"*.
2. **Prediction Prompt (5 min):**
   Before clicking **Step**, look at the initial histograms ($b_i(0)$ centered around `0.32`, $e_i(0)$ centered around `0.85`, $c = 3.0$, $\gamma = 4.0$). Predict:
   - After 40 steps, will `mean_public_expression` drift down toward `0.32`, or stay above `0.75`?
   - Now suppose you change `norm_nonlinearity` ($\gamma$) from `4.0` to `1.0` while keeping $c = 3.0$. What happens to `mean_public_expression`?
3. **Lab Execution (15 min):**
   Run the comparison directly in Python:
   ```python
   from hidden_dissent import HiddenDissentModel, compute_model_metrics

   for gamma in (4.0, 1.0):
       m = HiddenDissentModel(scenario="conformity_dissent", norm_nonlinearity=gamma, rng=42)
       for _ in range(60):
           m.step()
       print(f"gamma={gamma}:", compute_model_metrics(m))
   ```
4. **Reflection Checkpoint (10–15 min):**
   - Check your prediction against the output. Why did $c = 3.0$ fail to sustain falsification at $\gamma = 1.0$?
   - Inspect `mean_falsification_gap` vs. `hidden_dissent_fraction`. Can `mean_falsification_gap` be nonzero even if `hidden_dissent_fraction` is `0.0`? (Hint: check the definition of `hidden_dissent_fraction` around `0.5` in `src/hidden_dissent/metrics.py` lines 58–61.)

---

### Session 2: Information Diffusion vs. Bounded Confidence (50–60 min)

**Learning Goal:** Understand how noisy external evidence (`true_state`, `signal_quality`) interacts with selective attention ($\varepsilon$) and why hubs or signal quality can fail to move a skeptical population.

1. **Prediction Prompt (5 min):**
   Compare two modifications to the `combined` scenario (`init_belief_mean=0.32`, `init_expression_mean=0.85`, `true_state=0.15`, `dissent_cost=2.5`):
   - **Case A:** Set `signal_quality = 0.20` (noisy signals, lower credibility weight $w_{\text{info},i} = \lambda_{\text{info}}\bar{q}_i$).
   - **Case B:** Set `signal_quality = 0.90`, `confidence_bound = 0.15` (very narrow selective attention), and `signal_rate = 0.25`.
   Predict which case lowers `mean_public_expression` more, and whether `social_influence` ($\lambda_{\text{soc}}$) helps or hurts convergence toward `true_state = 0.15` when `init_expression_mean = 0.85`.
2. **Lab Execution (25 min):**
   Run a small Python perturbation experiment:
   ```python
   from hidden_dissent import HiddenDissentModel, compute_model_metrics

   cases = {
       "baseline_combined": {},
       "low_quality_q0.2": {"signal_quality": 0.20},
       "narrow_eps0.15": {"signal_quality": 0.90, "confidence_bound": 0.15, "signal_rate": 0.25},
       "high_soc_lam0.9": {"social_influence": 0.90, "confidence_bound": 0.90},
   }
   for label, overrides in cases.items():
       m = HiddenDissentModel(scenario="combined", rng=101, **overrides)
       for _ in range(80):
           m.step()
       met = compute_model_metrics(m)
       print(label, {k: round(met[k], 3) for k in ("mean_private_belief", "mean_public_expression", "hidden_dissent_fraction")})
   ```
3. **Interactive Visual Check (10 min):**
   In `solara run src/hidden_dissent/viz.py`, switch to `info_only` and step forward while watching `LiveSignalTransfersPanel`. Observe how green arrows (`sig_val < 0.5`) spread outward from seeded nodes for up to `signal_ttl = 3` hops with thinning arrow widths as `q_eff` decays by `delta_hop = 0.85`.
4. **Reflection Checkpoint (10–15 min):**
   Look at the `"high_soc_lam0.9"` output with wide `confidence_bound = 0.90`. When public expressions start at `0.85`, why can high social influence pull *private beliefs* up toward the false public norm? Explain why that is an informational-conformity feedback loop rather than pure evidence learning.

---

### Session 3: Network Topology, Homophily, and Unequal Influence (45–55 min)

**Learning Goal:** Distinguish topological clustering/hubs from homophilic segregation (`homophilic_sbm`) and unequal influence (`degree`, `lognormal`).

1. **Prediction Prompt (5 min):**
   In `homophilic_sbm`, as `homophily` $h$ rises from `0.0` to `0.9` with `signal_seed_mode = "fixed"` (only node `0`, which sits in `block 0`, receives external counter-evidence):
   - What happens to private beliefs in `block 0` vs. `block 1`?
   - Does `private_polarization` increase or decrease with $h$?
2. **Lab Execution (25 min):**
   Run this block-level diagnostic script:
   ```python
   import numpy as np
   from hidden_dissent import HiddenDissentModel, compute_model_metrics

   for h in (0.0, 0.5, 0.9):
       m = HiddenDissentModel(
           scenario="combined",
           network_type="homophilic_sbm",
           homophily=h,
           signal_seed_mode="fixed",
           signal_rate=1.0,
           rng=42,
       )
       for _ in range(80):
           m.step()
       b0 = [a.private_belief for a in m.agents if a.block == 0]
       b1 = [a.private_belief for a in m.agents if a.block == 1]
       met = compute_model_metrics(m)
       print(f"h={h}: block0_b={np.mean(b0):.3f}, block1_b={np.mean(b1):.3f}, priv_pol={met['private_polarization']:.3f}, gap={met['mean_falsification_gap']:.3f}")
   ```
   Next, compare `influence_mode="uniform"` vs. `"degree"` vs. `"lognormal"` on `barabasi_albert` with `signal_seed_mode="hubs"` vs. `"random"`.
3. **Reflection Checkpoint (15 min):**
   - Look at `src/hidden_dissent/network.py` lines 56–66. Verify how `p_in` and `p_out` are computed. What happens to total edges if `avg_degree` were so large that `p_avg * (1 + h) > 1.0`?
   - Why might a hub with `influence_mode="degree"` lock a Barabási–Albert neighborhood into falsification longer if the hub starts at $e = 0.85$?

---

### Session 4: Hysteresis, Bistability, and Institutional Shocks (50–60 min)

**Learning Goal:** Distinguish genuine nonlinear hysteresis from smooth linear relaxation, and compare cost-reduction shocks against observable network-rewiring shocks.

1. **Prediction Prompt (5 min):**
   Consider two populations with the exact same parameters (`conformity_dissent`, `dissent_cost=3.0`, `init_belief_mean=0.32`) except one starts at `init_expression_mean = 0.90` and the other at `init_expression_mean = 0.10`:
   - Predict the difference in final $\bar{e}(T)$ for $\gamma = 4.0$ vs. $\gamma = 1.0$.
   - In `institutional_shock` (`shock_step = 30`), compare `shock_type="dissent_cost"` (`shock_cost_multiplier=0.25`) against `shock_type="network_rewire"` (`shock_rewire_fraction=0.30`, `shock_homophily=0.80`). Which one collapses the false consensus? Why might rewiring toward similar *public* expressions fail to reveal private dissent?
2. **Lab Execution (25 min):**
   ```python
   from hidden_dissent import HiddenDissentModel, compute_model_metrics, cascade_jump_stats, hysteresis_area

   costs = [0.0, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0]
   for gamma in (4.0, 1.0):
       hi, lo = [], []
       for c in costs:
           for branch, e0 in ((hi, 0.90), (lo, 0.10)):
               m = HiddenDissentModel(scenario="conformity_dissent", dissent_cost=c, norm_nonlinearity=gamma, init_expression_mean=e0, rng=15)
               for _ in range(80):
                   m.step()
               branch.append(compute_model_metrics(m)["mean_public_expression"])
       print(f"gamma={gamma}: hysteresis_area={hysteresis_area(costs, hi, lo):.3f}")

   for s_type in ("dissent_cost", "network_rewire"):
       m = HiddenDissentModel(scenario="institutional_shock", shock_type=s_type, rng=42)
       for _ in range(80):
           m.step()
       df = m.datacollector.get_model_vars_dataframe()
       stats = cascade_jump_stats(df["mean_public_expression"].to_numpy())
       print(s_type, "final:", compute_model_metrics(m)["mean_public_expression"], "jump:", stats)
   ```
3. **Reflection Checkpoint (15 min):**
   - Look at `src/hidden_dissent/experiments.py` lines 363–405. Notice that our `hysteresis_area` experiment runs *independent* high-$e_0$ and low-$e_0$ ensembles at each $c$ rather than sequentially ramping $c$ up and down along one trajectory. What is the advantage of independent branch testing, and what extra insight would sequential continuation add?

---

### Session 5: Model Verification, Unit Tests, and Scientific Boundaries (45–55 min)

**Learning Goal:** Connect analytical invariants directly to automated `pytest` verification and practice spotting when an ABM result is an artifact vs. a genuine mechanism.

1. **Code-to-Test Trace (15 min):**
   Read `tests/test_math_updates.py` (especially `test_adversarial_privacy_invariance` and `test_synchronous_two_phase_agent_order_invariance`) and `tests/test_limits_and_edges.py`.
2. **Prediction Prompt (5 min):**
   Before running `pytest`, ask:
   - What would break if `OpinionAgent` modified `self.private_belief` directly inside `compute_next_state()` instead of using `_next_private_belief` + `commit_next_state()`? Which specific test would fail?
   - What would break in `bayesian_log_odds` if we removed the `if w_soc > 0.0:` short-circuit guard in `agent.py` line 132?
3. **Verification Lab (15 min):**
   Run the test suite:
   ```bash
   pytest -v
   ```
   Then run the quick CLI experiment check into a temporary directory (so you do not overwrite `results/`):
   ```bash
   python scripts/run_experiments.py --quick --output-dir _scratch_quick_check
   ```
   Inspect `_scratch_quick_check/nonlinearity_diagnostics.csv` and delete `_scratch_quick_check` when done.
4. **Reflection Checkpoint (15 min):**
   Write a three-sentence critique of what this model **cannot** prove about real-world revolutions or workplace conformity—focusing on dimensionless parameters, myopic best responses, and missing strategic inference. Check your critique against `docs/literature_review.md` Section 8.
