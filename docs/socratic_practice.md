# Interactive Socratic Practice Mode

Reading an explanation feels clear; defending an idea under live questioning reveals where your understanding is actually solid and where you are relying on memorized phrasing. This document sets up a structured **Socratic practice mode** for *Hidden Dissent, Visible Consensus*—useful both for self-testing and for preparing for SFI-style technical interviews.

---

## How to Use This Practice Mode

### Option A: Self-Paced Paper-and-Pencil Drill (20–30 minutes per track)
1. Pick one of the five tracks below.
2. Read **only Question 1** in the sequence. Write down or speak aloud your answer *before* opening the `<details>` diagnostic block.
3. Open the `<details>` block to check your reasoning against the **Diagnostic Checkpoint** and **Common Misconception**—then move to the **Follow-up Probe** (Turn 2) and **Edge-Case Stress Test** (Turn 3).
4. If you get stuck or catch a misconception, jump straight to the referenced file/line in `src/hidden_dissent/` or `tests/` and verify it in Python.

### Option B: AI-Assisted Live Socratic Session
Paste the prompt below into an LLM chat (with `docs/model_specification.md` and `src/hidden_dissent/` open alongside you) to turn it into an uncompromising but fair Socratic tutor:

> **Prompt:** *"Act as a Socratic interviewer testing my understanding of my Mesa ABM project (`Hidden Dissent, Visible Consensus`). Pick one track from `docs/socratic_practice.md`. Ask me ONE question at a time. Do not give me the answer, hints, or praise unless I explicitly ask for a hint. After I answer, probe any ambiguity, edge case, or hidden assumption in my answer before moving to the next turn. At the end of a 3–4 turn sequence, tell me which concepts I proved I understand and which gaps I should inspect in the codebase."*

---

## Track 1: Mathematical Derivations & Fixed Points

### Turn 1 (Opening Prompt)
In `OpinionAgent.compute_next_state` (`src/hidden_dissent/agent.py`), an agent updates its public expression via:
$$e_i(t+1) = \frac{b_i(t+1) + c_i(t)\, g_\gamma(\bar{e}_i^{\text{norm}}(t))}{1 + c_i(t)}.$$
Where does this formula come from, and what exact assumption about agent rationality does it encode?

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception (Click after answering)</summary>

- **Diagnostic Checkpoint:** You should derive it by taking $\frac{\partial U_i}{\partial e} = 0$ on the quadratic utility $U_i(e) = -\frac{1}{2}(e - b_i(t+1))^2 - \frac{c_i(t)}{2}(e - g_\gamma(\bar{e}_i^{\text{norm}}(t)))^2$, showing $-(e - b) - c(e - g_\gamma) = 0 \implies e^* = \frac{b + c g_\gamma}{1 + c}$. Crucially, this is a **myopic single-step best response** to neighbors' *previous-step* ($t$) expressions—agents do not forecast how their own statement will shift future peer norms or try to invert neighbors' falsification.
- **Common Misconception:** Describing $e_i(t+1)$ as a "long-run equilibrium" or "strategic game-theoretic Nash response." At any single step, it is purely myopic optimization against $\bar{e}_i^{\text{norm}}(t)$.

</details>

### Turn 2 (Follow-up Probe)
Why does `agent.py` define `w_anchor = self.stubbornness` and `w_self = 1.0 - w_anchor` rather than letting `w_self` be an independent free parameter or setting `w_self = 1.0` unconditionally? What breaks at $\lambda_{\text{anchor}} = 1.0$ if you do not pair them?

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception</summary>

- **Diagnostic Checkpoint:** Pairing $w_{\text{anchor}} + w_{\text{self}} = 1$ guarantees two things simultaneously: (1) the denominator $W_i(t) = w_{\text{anchor}} + w_{\text{self}} + w_{\text{soc},i}(t) + w_{\text{info},i}(t) \ge 1 > 0$ never divides by zero even if $\lambda_{\text{soc}} = \lambda_{\text{info}} = 0$; (2) at $\lambda_{\text{anchor}} = 1$, $w_{\text{self}} = 0$ so $b_i(t)$ drops out completely and the agent anchors cleanly on $b_i(0)$ (verified in `tests/test_limits_and_edges.py::test_pure_anchoring_limit`). If `w_self` stayed `1.0`, then $\lambda_{\text{anchor}} = 1$ would still put 50% weight on $b_i(t)$, breaking pure anchoring.
- **Common Misconception:** Saying "because weights in a convex combination must sum to 1." Notice $W_i(t)$ is *not* 1 in general—$w_{\text{soc}}$ and $w_{\text{info}}$ are added on top and normalized by $W_i(t)$. What must equal 1 is the *internal base sum* $w_{\text{anchor}} + w_{\text{self}}$.

</details>

### Turn 3 (Edge-Case Stress Test)
Compare `"convex_fj"` and `"bayesian_log_odds"` in `agent.py` (lines 119–136). Suppose an agent has `private_belief = 0.0`, `initial_belief = 0.0`, `stubbornness = 0.5`, `social_influence = 0.0`, and receives no signals (`received_signals = []`). In `"bayesian_log_odds"`, what would happen if we computed `w_soc * _logit_delta(e_att)` without the `if w_soc > 0.0:` guard? And even *with* the guard, why is `test_pure_anchoring_limit` (`tests/test_limits_and_edges.py` lines 140–146) careful about exact `0.0` and `1.0` values?

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception</summary>

- **Diagnostic Checkpoint:** Wait—when `w_soc == 0.0`, `0.0 * _logit_delta(0.0)` is `0.0` in pure arithmetic *unless* $\operatorname{logit}(0) = -\infty$, in which case `0.0 * (-inf)` produces `NaN` in IEEE-754! Even with `_LOGIT_DELTA = 1e-4`, short-circuiting avoids unnecessary `log` calls and prevents any future $\delta \to 0$ limit from producing `NaN`. Second, for interior vs. boundary beliefs: `_logit_delta(0.0)` clamps `0.0` up to `1e-4` ($\ln(10^{-4}/(1-10^{-4})) \approx -9.2102$), so `_expit(_logit_delta(0.0))` returns `1e-4`, **not** `0.0`! That is why `test_pure_anchoring_limit` clamps test inputs into `[0.01, 0.99]` for `bayesian_log_odds`—exact $\{0, 1\}$ boundaries are distorted by $\delta$-clipping.
- **Common Misconception:** Assuming `expit(logit_delta(p)) == p` for all $p \in [0, 1]$. It fails on $[0, \delta)$ and $(1 - \delta, 1]$.

</details>

---

## Track 2: Coding & Mesa 3.5 Architecture

### Turn 1 (Opening Prompt)
Walk through what happens in `HiddenDissentModel.step()` (`src/hidden_dissent/model.py`, lines 324–335). Why are `compute_next_state` and `commit_next_state` split into two separate `self.agents.do(...)` passes instead of updating `self.private_belief` and `self.public_expression` inside a single `step()` method on `OpinionAgent`?

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception</summary>

- **Diagnostic Checkpoint:** A single-pass update mutates `agent.public_expression` in place as Mesa iterates over `self.agents`, meaning agents updated later in the same step read neighbors' $t+1$ expressions while earlier agents read $t$ expressions. That introduces **activation-order artifacts** (especially in synchronous fixed-point equations or when comparing `node_id` ordering). Splitting compute and commit guarantees exact order invariance, which `test_synchronous_two_phase_agent_order_invariance` verifies by running forward vs. reversed agent lists.
- **Common Misconception:** Claiming Mesa 3.5 `self.agents.do(...)` automatically buffers states. It does not—`AgentSet.do()` simply calls the named method sequentially on each agent in the set.

</details>

### Turn 2 (Follow-up Probe)
Look at `src/hidden_dissent/viz.py` lines 22–41 (`_SolaraHiddenDissentModel`). Why does `viz.py` subclass `HiddenDissentModel` and set `self._scenario = None` instead of passing `HiddenDissentModel` directly to `SolaraViz`?

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception</summary>

- **Diagnostic Checkpoint:** In Mesa 3.5.5, `mesa.Model.__init__` initializes an internal `self.scenario` (`_scenario`) to an empty `mesa.experimental.scenarios.Scenario` object. When `SolaraViz`'s `ModelController.do_reset()` reads model attributes back into `model_params` on Reset, a non-`None` `Scenario` object collides with our string `"scenario"` parameter in `model_params` (`"info_only"`, `"combined"`, etc.). Setting `self._scenario = None` in the UI adapter preserves `HiddenDissentModel` cleanly without polluting the scientific model with UI workarounds.
- **Common Misconception:** Thinking `self.scenario_name` is what collides with Mesa. Our scientific model stores `self.scenario_name`, while Mesa's own `Model.scenario` property backs `self._scenario`.

</details>

### Turn 3 (Edge-Case Stress Test)
Suppose a peer reviewer asks: *"How do I know your `network_rewire` shock or your bounded-confidence filter doesn't accidentally peek at `private_belief`?"* Point to the exact architectural boundaries and the exact automated tests that prove privacy invariance.

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception</summary>

- **Diagnostic Checkpoint:** Three concrete proofs:
  1. **API boundary (`network.py` line 94):** `rewire_network_step` accepts `public_expressions: dict[int, float]`, never agent objects or `private_belief`.
  2. **Agent update (`agent.py` lines 98, 107, 162):** Both `att_neighbors` and `e_norm` read `nbr.public_expression` and `nbr.influence_weight` only.
  3. **Adversarial tests (`test_math_updates.py::test_adversarial_privacy_invariance` and `test_network_and_scenarios.py::test_network_rewire_shock_preserves_state_and_is_privacy_invariant`):** Both scramble neighbors' `private_belief` (and `initial_belief` in the step test) while holding `public_expression`, weights, and `rng` fixed, asserting bit-for-bit identical outcomes (`abs=0.0` / exact edge-set equality).
- **Common Misconception:** Saying "the UI has a red label saying private beliefs are unobservable." A label in `viz.py` is documentation, not enforcement.

</details>

---

## Track 3: Experimental Controls & Statistical Rigor

### Turn 1 (Opening Prompt)
Why does `src/hidden_dissent/network.py` (lines 56–66) parameterize `homophilic_sbm` using $p_{\text{out}} = p_{\text{avg}}(1 - h)$ and $p_{\text{in}} = \min(1, p_{\text{avg}}(1 + h))$ instead of holding $p_{\text{in}}$ fixed and only lowering $p_{\text{out}}$ as $h$ increases?

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception</summary>

- **Diagnostic Checkpoint:** If you held $p_{\text{in}}$ fixed and only lowered $p_{\text{out}}$, total graph density and average degree would drop sharply as $h \to 1$. Then any difference in signal diffusion or falsification gap across $h$ would be confounded with sparser connectivity! Scaling $p_{\text{in}}$ up by $(1 + h)$ as $p_{\text{out}}$ falls by $(1 - h)$ keeps $\frac{1}{2}(p_{\text{in}} + p_{\text{out}}) = p_{\text{avg}}$ (so long as $p_{\text{avg}}(1 + h) \le 1$), isolating **community segregation** from **average degree**.
- **Common Misconception:** Claiming $p_{\text{in}}$ and $p_{\text{out}}$ always keep exact degree $k$ for *all* $k$ and $h$. Notice the `min(1.0, ...)` cap: for very dense graphs where $p_{\text{avg}}(1 + h) > 1$, degree would drop—which is why `avg_degree=6, n_agents=80` ($p_{\text{avg}} \approx 0.076$) stays well below `0.5`.

</details>

### Turn 2 (Follow-up Probe)
In `src/hidden_dissent/experiments.py` (lines 452–453), every condition uses the same `seeds = list(range(100, 100 + n_seeds))`. Why use **paired common random seeds** across scenarios/ablations instead of drawing fresh random seeds per parameter value, and what statistical summary does `analysis.py` compute across those seeds?

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception</summary>

- **Diagnostic Checkpoint:** Using the same seed list across conditions is **Common Random Numbers (CRN)** variance reduction: identical seeds share the same initial network draws and baseline heterogeneity where parameter differences allow, reducing Monte Carlo comparison noise between treatments (e.g., $\gamma=1$ vs $\gamma=4$). Across seeds, `summarize_across_seeds` (`analysis.py` lines 17–92) computes both parametric (`mean`, `ddof=1` `std`, 95% Student-$t$ confidence intervals) and non-parametric (`median`, `IQR`) summaries—important because near tipping thresholds seed outcomes can be skewed or bimodal!
- **Common Misconception:** Treating `95% t-CI` across 20 simulation seeds as a "statistical test of real-world truth." It only measures Monte Carlo uncertainty over stochastic draws of *this model*.

</details>

### Turn 3 (Edge-Case Stress Test)
Look at `_run_sensitivity_oat` (`experiments.py`, lines 276–321) and `compute_oat_sensitivity` (`analysis.py`, lines 95–170). Suppose a parameter sits right on a saddle-node threshold in the `combined` scenario. Why can a $\pm 20\%$ OAT tornado chart mislead you if you read it without looking at the 2D `dissent_cost x signal_quality` heatmap (`_run_sensitivity_2d`)?

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception</summary>

- **Diagnostic Checkpoint:** Two reasons: (1) **Interaction effects**—changing `dissent_cost` by $\pm 20\%$ at `signal_quality = 0.85` may do little if evidence is already strong or weak, whereas changing both `dissent_cost` and `signal_quality` jointly crosses the phase boundary shown in the 2D heatmap; (2) **Local vs. global nonlinearity**—around a steep threshold, a $\pm 20\%$ step might miss a cliff just beyond $+20\%$ or straddle a cliff asymmetrically (`low_delta` vs `high_delta`).
- **Common Misconception:** Assuming OAT ranking tells you which parameter is "universally most important" everywhere in parameter space. OAT sensitivity is strictly local to the chosen baseline (`combined`).

</details>

---

## Track 4: Nonlinearity vs. Linear Artifacts

### Turn 1 (Opening Prompt)
Imagine you run a sweep over `dissent_cost` $c \in [0, 4]$ and plot the final `mean_public_expression` $\bar{e}_T$, seeing a steep drop around some $c^*$. A skeptical advisor says: *"How do I know that's a genuine nonlinear tipping point / bistable regime rather than a steep but smooth monotonic curve?"* What three diagnostics in `metrics.py` and `experiments.py` answer that question?

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception</summary>

- **Diagnostic Checkpoint:**
  1. **Direct Linear Ablation ($\gamma = 1.0$ vs. $\gamma = 4.0$):** Compare both the `dissent_cost` sweep and `hysteresis` against $\gamma = 1.0$, where $g_1(m) = m$ guarantees a unique fixed point $e^* = b$ in the homogeneous limit.
  2. **Hysteresis Loop Area (`hysteresis_area`):** Initialize independent runs at `init_expression_mean = 0.90` vs. `0.10` holding `init_belief_mean = 0.32`. A smooth monotonic system converges to the same curve regardless of $e_0$ ($\Delta_{\text{hyst}} \approx 0$); a bistable nonlinear system locks into distinct upper and lower branches ($\Delta_{\text{hyst}} \gg 0$).
  3. **Bimodality Coefficient (`bimodality_coefficient`) &amp; Susceptibility ($\chi$):** Near a critical threshold, stochastic seed realizations split between the two attractors, pushing $BC > 5/9 \approx 0.556$ and spiking seed variance $\chi = N \cdot \operatorname{Var}_{\text{seeds}}(\bar{e}_T)$.
- **Common Misconception:** Calling any steep S-shaped curve in a plot a "phase transition" or "tipping point." Even a logistic function of a linear model can look steep without having multiple equilibria or hysteresis.

</details>

### Turn 2 (Follow-up Probe)
Walk through the analytical fixed-point equation for a homogeneous population with constant private belief $b = 0.30$, dissent cost $c = 3.0$, and $\gamma = 4.0$:
$$e^* = \frac{0.30 + 3.0\,g_4(e^*)}{4.0}.$$
Evaluate the right-hand side at $e = 0.1$, $e = 0.5$, and $e = 0.85$ mentally or on scratch paper. Which fixed points are stable, and why is the middle root unstable?

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception</summary>

- **Diagnostic Checkpoint:**
  - At $e = 0.1$: $g_4(0.1) = \frac{10^{-4}}{10^{-4} + 0.6561} \approx 1.5\times 10^{-4}$, so $f(0.1) \approx 0.075 < 0.1$ (and at $e=0.075$, $f(0.075) \approx 0.075$, slope $f'(e^*_{\text{low}}) < 1$: **stable**).
  - At $e = 0.5$: $g_4(0.5) = 0.5$, so $f(0.5) = \frac{0.30 + 1.5}{4.0} = 0.45 < 0.5$. Slightly above $0.5$, $g_4$ rises very steeply (slope $g_4'(0.5) = \gamma = 4$), so $f'(e) = \frac{3}{4}\cdot 4 = 3 > 1$! Thus the middle intersection ($e^*_{\text{mid}} \approx 0.53$) has derivative $> 1$ and is **unstable**: perturbations below it collapse to $e^*_{\text{low}}$, and perturbations above it climb to $e^*_{\text{high}}$.
  - At $e = 0.85$: $g_4(0.85) = \frac{0.522}{0.522 + 0.0005} \approx 0.999$, so $f(0.85) \approx \frac{0.30 + 2.997}{4} \approx 0.824$ (stabilizing near $e^*_{\text{high}} \approx 0.82$, slope $< 1$: **stable**).
- **Common Misconception:** Thinking $e = 0.5$ is always the unstable root. Because $b = 0.30 < 0.5$ pulls expressions downward, the unstable root shifts *above* $0.5$ (to $\approx 0.53$).

</details>

### Turn 3 (Edge-Case Stress Test)
Look closely at `bimodality_coefficient` (`metrics.py`, lines 76–92). Suppose across 20 seeds at $c = 2.5$, 10 seeds finish at $\bar{e}_T = 0.80$ and 10 seeds finish at $\bar{e}_T = 0.20$. What does $BC$ return? Now suppose *all* 20 seeds finish identically at $\bar{e}_T = 0.82$. What does $BC$ return, and why is `m2 <= 1e-12` explicitly guarded?

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception</summary>

- **Diagnostic Checkpoint:** For a symmetric two-point split $\{0.20, 0.80\}$, skewness $g_1 = 0$ and excess kurtosis $g_2 = -2$, so $BC = \frac{0 + 1}{-2 + 3} = 1.0 > 5/9$. When all 20 seeds converge to the *same* attractor (`0.82`), variance $m_2 \approx 0$ (aside from tiny floating-point jitter). Without the `m2 <= 1e-12` guard, dividing $m_3 / m_2^{1.5}$ and $m_4 / m_2^2$ on floating-point rounding noise would produce spurious `BC` values or `ZeroDivisionError`/`NaN`. With the guard, it cleanly returns `0.0`.
- **Common Misconception:** Thinking a low $BC$ at high $c$ proves there is no bistability! Far inside the bistable region ($c = 3.5$), *every* seed started at $e_0 = 0.85$ may stay on the upper branch ($m_2 \approx 0 \implies BC \approx 0$). That is why you need **both** $BC$/$\chi$ (which peak *near the boundary* where seeds split) **and** hysteresis (which separates the two branches *across* the bistable region).

</details>

---

## Track 5: Philosophical Limits of ABMs & Empirical Humility

### Turn 1 (Opening Prompt)
Suppose the `institutional_shock` simulation drops `mean_falsification_gap` from `0.50` to `0.08` right after step 30 (`shock_cost_multiplier = 0.25`). What can you legitimately conclude from that result, and what would be scientifically dishonest to claim?

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception</summary>

- **Diagnostic Checkpoint:** You can conclude **logical sufficiency within the model's assumptions**: an exogenous drop in conformity cost under nonlinear norm salience is *sufficient* to collapse entrenched pluralistic ignorance into an abrupt cascade even without large prior shifts in private beliefs. You **cannot** claim empirical proof that any specific historical revolution happened this way, nor can you treat `dissent_cost = 3.0` or `T = 30` as real-world measurements or calibrated forecasts.
- **Common Misconception:** Slipping from "our model generates an abrupt collapse after a cost shock" to "therefore real political revolutions are caused by $c$ falling by 75%." An ABM proves mechanism feasibility, not empirical uniqueness or parameter calibration.

</details>

### Turn 2 (Follow-up Probe)
Name two real-world behavioral mechanisms of conformity and opinion formation that *Hidden Dissent, Visible Consensus* deliberately leaves out, and predict how adding one of them could change the model's behavior.

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception</summary>

- **Diagnostic Checkpoint:** Three core omissions documented in `docs/literature_review.md` Section 8:
  1. **Inverse / strategic inference:** Real people sometimes suspect others are faking enthusiasm ("everyone is clapping, so maybe they're scared too"). If agents inferred lower credibility from suspiciously uniform $e_j$, conformity might unravel faster.
  2. **Secondary enforcement (Centola et al., 2005):** Agents here do not choose whether to punish non-compliers to prove loyalty; `dissent_cost` $c_i$ is exogenous. Endogenizing sanctioning could create self-enforcing spirals even when $c_i(0)$ starts small.
  3. **Strategic forward-looking coordination:** Dissidents cannot form secret coalitions or time joint declarations.
- **Common Misconception:** Treating simplicity as a bug. Minimalism is intentional so ablations remain interpretable—provided you state clearly what the minimal model omits.

</details>

### Turn 3 (Edge-Case Stress Test)
A critic says: *"Your model has over 25 parameters in `SimulationConfig`! Isn't an ABM with that many knobs able to produce anything you want?"* How do you defend the model's parameter count honestly without pretending it is parameter-free?

<details>
<summary>Diagnostic Checkpoint &amp; Common Misconception</summary>

- **Diagnostic Checkpoint:** Acknowledge the degrees-of-freedom critique directly, then point to three safeguards in the architecture:
  1. **Modular sub-regimes:** Many parameters govern isolated sub-mechanisms (e.g., `shock_*` only fires if `shock_step` is set; `signal_*` turns off cleanly at `signal_rate = 0` or `info_weight = 0`).
  2. **Benchmark scenarios &amp; limiting ablations:** Each mechanism is tested first in isolation (`info_only`, `social_influence`, `conformity_dissent`) and against analytical special cases ($\lambda_{\text{soc}} = 0$, $c_i = 0$, $\gamma = 1$, `bayesian_log_odds` vs `convex_fj`).
  3. **Systematic sweeps + uncertainty:** Rather than cherry-picking one lucky seed or parameter tuple, `experiments.py` runs 20-seed ensembles, 1D/2D grids, and $\pm 20\%$ OAT sensitivity checks to map where behavior is robust vs. fragile.
- **Common Misconception:** Answering "no, all parameters are fixed from literature." Most parameters in `SimulationConfig` are exploratory dimensionless dials, and pretending otherwise would overstate calibration.

</details>
