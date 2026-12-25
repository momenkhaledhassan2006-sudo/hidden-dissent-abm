# Hands-On Learning Exercises

These eight progressive exercises let you learn the *Hidden Dissent, Visible Consensus* model by building, inspecting, and modifying small Python scripts directly. Run each snippet from the repository root inside your installed virtual environment (`python -c "..."` or by saving a temporary script outside tracked `src/`).

---

## Exercise 1 (Beginner): Create One `OpinionAgent` Manually

**Goal:** Create a minimal `HiddenDissentModel` and inspect a single `OpinionAgent` with custom `private_belief` ($b$) and `public_expression` ($e$).

**Task:** Run the snippet below and verify the agent's initial belief, expression, and falsification gap.

```python
from hidden_dissent.model import HiddenDissentModel

model = HiddenDissentModel(
    n_agents=1,
    avg_degree=0,
    init_belief_mean=0.25,
    init_belief_std=0.0,
    init_expression_mean=0.80,
    init_expression_std=0.0,
    rng=42,
)

agent = model._node_to_agent[0]
gap = abs(agent.public_expression - agent.private_belief)
print(f"node_id={agent.node_id}, b={agent.private_belief:.2f}, e={agent.public_expression:.2f}, gap={gap:.2f}")
```

**Expected output:**
```text
node_id=0, b=0.25, e=0.80, gap=0.55
```

**Reflection question:** What happens if you call `model.step()` once on this isolated 1-agent model (`avg_degree=0`, `signal_rate=0.20`)? Try printing `b` and `e` after `model.step()`.  
*Hint:* With zero neighbors ($\mathcal{N}(0) = \emptyset$), `OpinionAgent.compute_next_state` sets $e_0(t+1) = b_0(t+1)$ immediately—there is nobody nearby to conform to.

---

## Exercise 2 (Beginner): Compute a Weighted Average by Hand and in Python

**Goal:** Verify the `convex_fj` private belief update and public expression update by hand, then match the exact result in Python.

**Hand calculation setup:**
Suppose an agent has:
- $b_i(0) = 0.30$, $b_i(t) = 0.30$, $\lambda_{\text{anchor}} = 0.25$ (so $w_{\text{anchor}} = 0.25$, $w_{\text{self}} = 0.75$)
- One neighbor with $e_1(t) = 0.50$, $\varepsilon = 0.35$, $\lambda_{\text{soc}} = 0.35$, $\chi_i = 1.0$ (since $|0.50 - 0.30| = 0.20 \le 0.35$, neighbor 1 is in $\mathcal{A}_i$)
- One received signal $(s = 0.15, r = 0.85)$ with $\lambda_{\text{info}} = 0.60$ (so $w_{\text{info}} = 0.60 \times 0.85 = 0.51$)
- Dissent cost $c_i = 2.0$, norm nonlinearity $\gamma = 1.0$ (linear Hill salience: $g_1(0.50) = 0.50$).

1. Compute $W_i = 0.25 + 0.75 + 0.35 + 0.51$ by hand.
2. Compute $b_i(t+1) = (0.25(0.30) + 0.75(0.30) + 0.35(0.50) + 0.51(0.15)) / W_i$.
3. Compute $e_i(t+1) = (b_i(t+1) + 2.0 \times 0.50) / (1 + 2.0)$.

**Verify in Python:**

```python
from hidden_dissent.model import HiddenDissentModel

model = HiddenDissentModel(
    n_agents=2,
    avg_degree=1,
    network_type="watts_strogatz",
    stubbornness=0.25,
    social_influence=0.35,
    info_weight=0.60,
    confidence_bound=0.35,
    dissent_cost=2.0,
    norm_nonlinearity=1.0,
    signal_rate=0.0,
    rng=1,
)

a0, a1 = model._node_to_agent[0], model._node_to_agent[1]
a0.initial_belief = 0.30
a0.private_belief = 0.30
a0.public_expression = 0.30
a1.public_expression = 0.50
a0.received_signals = [(0.15, 0.85)]

a0.compute_next_state()
a0.commit_next_state()
print(f"b_next={a0.private_belief:.6f}, e_next={a0.public_expression:.6f}")
```

**Expected output:**
```text
b_next=0.296505, e_next=0.432168
```

*Solution check:* $W_i = 1.86$, numerator $= 0.5515$, $0.5515 / 1.86 = 0.296505$, and $(0.296505 + 1.0) / 3.0 = 0.432168$.

---

## Exercise 3 (Intermediate): Connect Agents with Directed Trust and Relationship Strength

**Goal:** Build a 3-agent triangle (`0`, `1`, `2`), inspect `model.relationship_graph`, and make trust asymmetric ($T_{01} \neq T_{10}$).

```python
from hidden_dissent.model import HiddenDissentModel

model = HiddenDissentModel(
    n_agents=3,
    avg_degree=2,
    network_type="watts_strogatz",
    influence_mode="heterogeneous",
    rng=7,
)

rel = model.relationship_graph
print("Directed edges:", sorted(rel.edges()))
print("Default (1->0):", rel[1][0])
print("Default (0->1):", rel[0][1])

# Make receiver 0 trust source 1 strongly (0.95), while 1 distrusts 0 (0.10)
rel[1][0]["trust"] = 0.95
rel[0][1]["trust"] = 0.10
rel[1][0]["relationship_strength"] = 0.20
rel[0][1]["relationship_strength"] = 0.20

print("Updated trust 0 trusts 1:", rel[1][0]["trust"])
print("Updated trust 1 trusts 0:", rel[0][1]["trust"])
```

**Expected behaviour:** Notice that in `relationship_graph`, edge `(j, i)` stores receiver `i`'s trust in source `j` (`T_{ij}`). Editing `rel[1][0]["trust"]` changes how much agent `0` trusts agent `1` without changing `rel[0][1]["trust"]`.

---

## Exercise 4 (Intermediate): Change Experience and Trust, and Compare $\alpha^{\text{ep}}$ vs. $\alpha^{\text{norm}}$

**Goal:** Observe how separating $\beta^{\text{ep}}$ and $\beta^{\text{norm}}$ allows a receiver `0` to trust an expert neighbor `1` for private belief revision ($\alpha^{\text{ep}}$) while following a close non-expert neighbor `2` for public conformity ($\alpha^{\text{norm}}$).

```python
from hidden_dissent.agent import compute_directed_potentials
from hidden_dissent.model import HiddenDissentModel

model = HiddenDissentModel(
    n_agents=3,
    avg_degree=2,
    influence_mode="heterogeneous",
    beta_experience_ep=3.0,
    beta_trust_ep=2.0,
    beta_relationship_norm=3.0,
    rng=10,
)

a0, a1, a2 = model._node_to_agent[0], model._node_to_agent[1], model._node_to_agent[2]

# Neighbor 1: high topic_experience_score, high trust, weak relationship
a1.topic_experience_score = 0.95
model.relationship_graph[1][0]["trust"] = 0.90
model.relationship_graph[1][0]["relationship_strength"] = 0.10

# Neighbor 2: low topic_experience_score, low trust, very close relationship
a2.topic_experience_score = 0.10
model.relationship_graph[2][0]["trust"] = 0.20
model.relationship_graph[2][0]["relationship_strength"] = 0.95

v1_ep, v1_norm = compute_directed_potentials(a0, a1, model.relationship_graph, model.config)
v2_ep, v2_norm = compute_directed_potentials(a0, a2, model.relationship_graph, model.config)

alpha_1_ep = v1_ep / (v1_ep + v2_ep)
alpha_2_ep = v2_ep / (v1_ep + v2_ep)
alpha_1_norm = v1_norm / (v1_norm + v2_norm)
alpha_2_norm = v2_norm / (v1_norm + v2_norm)

print(f"Epistemic shares: alpha_1={alpha_1_ep:.3f}, alpha_2={alpha_2_ep:.3f}")
print(f"Normative shares: alpha_1={alpha_1_norm:.3f}, alpha_2={alpha_2_norm:.3f}")
```

**Expected output:**
```text
Epistemic shares: alpha_1=0.981, alpha_2=0.019
Normative shares: alpha_1=0.072, alpha_2=0.928
```

**Challenge:** Set all `beta_*` parameters to `0.0` in the snippet above and verify that both epistemic and normative shares collapse to `0.500, 0.500`.

---

## Exercise 5 (Intermediate): Introduce or Modify an Agent Characteristic

**Goal:** Practice modifying model parameters or agent attributes in memory to test a custom hypothesis—for example, giving half the population zero dissent cost ($c_i = 0.0$, "committed vocal dissenters") and half high dissent cost ($c_i = 3.0$).

```python
from hidden_dissent.metrics import compute_model_metrics
from hidden_dissent.model import HiddenDissentModel

model = HiddenDissentModel(scenario="conformity_dissent", n_agents=40, rng=42)

# Make the first 10 agents fearless vocal dissenters (c_i = 0)
for nid in range(10):
    model._node_to_agent[nid].dissent_cost = 0.0

for _ in range(40):
    model.step()

m = compute_model_metrics(model)
print(
    f"mean_b={m['mean_private_belief']:.3f}, "
    f"mean_e={m['mean_public_expression']:.3f}, "
    f"hidden_dissent={m['hidden_dissent_fraction']:.3f}"
)
```

**Exploration prompt:** Vary the number of fearless agents from `0` to `20` out of `40`. At what fraction of fearless agents does the remaining population's public conformity unravel?

---

## Exercise 6 (Intermediate): Run a Small Multi-Seed Simulation

**Goal:** Use `run_single_experiment` and `summarize_across_seeds` to measure variation across 5 random seeds in a few seconds.

```python
import pandas as pd
from dataclasses import replace
from hidden_dissent.analysis import summarize_across_seeds
from hidden_dissent.config import get_scenario_config
from hidden_dissent.experiments import run_single_experiment

cfg = replace(get_scenario_config("emergence_skewed"), steps=40, collect_agent_data=False)
rows = []
for seed in range(100, 105):
    df = run_single_experiment(cfg, seed=seed)
    rows.append(df.iloc[-1].to_dict())

final_df = pd.DataFrame(rows)
summary = summarize_across_seeds(
    final_df,
    group_cols=[],
    metric_cols=["mean_private_belief", "mean_public_expression", "mean_falsification_gap"],
)
print(summary.round(4).to_string(index=False))
```

**Hint:** Notice how `summarize_across_seeds` automatically returns `_mean`, `_std`, `_median`, `_iqr`, `_q05`, `_q95`, `_ci95_low`, and `_ci95_high`.

---

## Exercise 7 (Advanced): Compare Equal vs. Heterogeneous Influence

**Goal:** Run a paired seed-by-seed comparison between `uniform` (equal influence) and `heterogeneous` influence on the `combined` persistence scenario, holding the random seed constant.

```python
from dataclasses import replace
from hidden_dissent.config import get_scenario_config
from hidden_dissent.experiments import HETEROGENEOUS_PRESET, run_single_experiment

base = replace(get_scenario_config("combined"), collect_agent_data=False)
het = replace(base, **HETEROGENEOUS_PRESET)

for seed in (100, 101, 102):
    df_eq = run_single_experiment(base, seed=seed)
    df_het = run_single_experiment(het, seed=seed)
    g_eq = df_eq.iloc[-1]["mean_falsification_gap"]
    g_het = df_het.iloc[-1]["mean_falsification_gap"]
    hd_eq = df_eq.iloc[-1]["hidden_dissent_fraction"]
    hd_het = df_het.iloc[-1]["hidden_dissent_fraction"]
    print(f"seed={seed}: gap equal={g_eq:.4f} vs het={g_het:.4f} | hidden equal={hd_eq:.3f} vs het={hd_het:.3f}")
```

**Expected insight:** Heterogeneous weights redistribute *who* shapes private beliefs and public norms (raising influence inequality), while changing population-level averages only modestly (~1–3 percentage points) under random seeding.

---

## Exercise 8 (Advanced): Plot Private vs. Public Trajectories with Matplotlib

**Goal:** Run `institutional_shock` (cost drop at step 30) vs. `transition_network_rewire` (observable rewiring at step 30) and plot both $\bar{b}(t)$ and $\bar{e}(t)$ trajectories using Matplotlib.

```python
from dataclasses import replace
import matplotlib.pyplot as plt
from hidden_dissent.config import get_scenario_config
from hidden_dissent.experiments import run_single_experiment

cfg_cost = replace(get_scenario_config("institutional_shock"), collect_agent_data=False)
cfg_rewire = replace(get_scenario_config("transition_network_rewire"), collect_agent_data=False)

df_cost = run_single_experiment(cfg_cost, seed=100)
df_rewire = run_single_experiment(cfg_rewire, seed=100)

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, df, title in (
    (axes[0], df_cost, "Dissent Cost Drop (step 30)"),
    (axes[1], df_rewire, "Observable Rewiring (step 30)"),
):
    ax.plot(df["step"], df["mean_private_belief"], label="Private belief b(t)", ls="--", color="#0072B2")
    ax.plot(df["step"], df["mean_public_expression"], label="Public expression e(t)", lw=2, color="#D55E00")
    ax.axvline(30, color="#444444", ls=":", lw=1)
    ax.set_title(title)
    ax.set_xlabel("Step t")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)

axes[0].set_ylabel("Population mean")
fig.tight_layout()
fig.savefig("_tmp_exercise8.png", dpi=150)
print("Saved _tmp_exercise8.png")
```

*(Delete `_tmp_exercise8.png` when finished, or inspect it locally—`_tmp*` files are ignored by `.gitignore`.)*
