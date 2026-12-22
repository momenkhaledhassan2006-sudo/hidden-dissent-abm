# Hidden Dissent, Visible Consensus

**An Agent-Based Model of Private Beliefs, Public Expression, and Social Change (Mesa 3.5)**

*Hidden Dissent, Visible Consensus* is an independent research project exploring how apparent public unanimity can persist alongside widespread private disagreement—and when incoming evidence, network structure, or institutional shocks cause a fragile consensus to unravel.

Built with **Python 3.14** and **Mesa 3.5.5** (`mesa.Model`, `mesa.discrete_space.CellAgent`, `mesa.discrete_space.Network`, `mesa.DataCollector`, `mesa.batch_run`, and `mesa.visualization.SolaraViz`), the model synthesizes Friedkin–Johnsen opinion anchoring, Hegselmann–Krause bounded confidence, multi-hop noisy signal diffusion, and nonlinear Kuran-style reputational conformity while enforcing **strict non-observability of private beliefs**.

---

## Core Design Principle: Strict Non-Observability

Every agent $i \in \{0, \dots, N-1\}$ holds two continuous states in $[0, 1]$:
- **Private belief $b_i(t)$:** strictly internal and **never** readable by any other agent $j \neq i$ or by network rewiring rules.
- **Public expression $e_i(t)$:** observable to network neighbors $j \in \mathcal{N}(i)$.

Each synchronous step executes five phases (`HiddenDissentModel.step` in `src/hidden_dissent/model.py`):
1. **Within-step BFS signal diffusion** around `true_state` with noise scale $\sigma_{\text{sig}}(1 - q)$ and per-hop quality decay $\delta_{\text{hop}}$.
2. **Stage compute (`compute_next_state`):** updates $b_i(t+1)$ via anchored Friedkin–Johnsen pooling (`convex_fj` default, or `bayesian_log_odds` ablation) over initial belief, current belief, $\varepsilon$-filtered neighbor *public* expressions, and received signals; then computes $e_i(t+1) = \frac{b_i(t+1) + c_i(t)\,g_\gamma(\bar{e}_i^{\text{norm}}(t))}{1 + c_i(t)}$ over the full neighborhood norm.
3. **Commit (`commit_next_state`):** atomically commits $(b_i(t+1), e_i(t+1))$ to avoid activation-order artifacts.
4. **Shock phase (optional, at `shock_step`):** scales `dissent_cost` (`shock_type="dissent_cost"`) or rewires edges using only observable `public_expression` (`shock_type="network_rewire"`).
5. **Data collection:** records 9 model-level metrics and agent states.

---

## Repository Structure

```text
├── README.md
├── CONTRIBUTIONS_AND_AI_USE.md      # Authorship, AI-assisted workflow, verification & ethics
├── pyproject.toml                   # Package metadata and dependencies (mesa[rec]>=3.5.0,<3.6.0)
├── src/hidden_dissent/
│   ├── __init__.py                  # Public scientific API (decoupled from UI/sweeps)
│   ├── config.py                    # SimulationConfig validation & 5 canonical scenario presets
│   ├── network.py                   # ER, WS, BA, degree-preserving SBM & observable rewiring
│   ├── agent.py                     # OpinionAgent two-phase belief & expression rules
│   ├── model.py                     # HiddenDissentModel, BFS signal diffusion & shocks
│   ├── metrics.py                   # Population metrics, norm_salience, BC, hysteresis & jump stats
│   ├── experiments.py               # Multi-seed suites, sweeps, ablations & hysteresis runs
│   ├── analysis.py                  # Seed summaries (95% t-CI, median/IQR), OAT & 8 PNG figures
│   └── viz.py                       # Decoupled SolaraViz interactive dashboard
├── scripts/
│   └── run_experiments.py           # CLI entry point (--quick / --full / --output-dir)
├── tests/                           # 76 automated pytest checks
│   ├── conftest.py
│   ├── test_math_updates.py         # Exact math & adversarial privacy-invariance tests
│   ├── test_limits_and_edges.py     # c=0, lambda_soc=0, eta=0, anchoring, N=1 & config bounds
│   ├── test_reproducibility.py      # Fixed-seed determinism & mesa.batch_run parity
│   ├── test_network_and_scenarios.py
│   └── test_viz_decoupling.py       # Headless import & AST decoupling verification
├── results/                         # Generated 20-seed CSV tables & fig1–fig8 PNG plots
└── docs/
    ├── literature_review.md         # Verified literature synthesis & comparative table
    ├── model_specification.md       # Complete mathematical spec & decision log
    ├── research_report.md           # Critical analysis of 20-seed findings & limitations
    ├── learning_guide.md            # Conceptual primer + 5 active-learning sessions
    ├── walkthrough.md               # Equation-by-equation & file-by-file code walkthrough
    ├── summaries.md                 # 60–90s, 3-min, 5-min, and 1-page summaries
    ├── interview_qa.md              # 30 critical Q&As for SFI / faculty interviews
    ├── socratic_practice.md         # Multi-turn self-paced & AI-assisted Socratic tracks
    └── sfi_research_statements.md   # SFI UCR drafts (Version A proposed & Version B ongoing)
```

---

## Quickstart & Commands

### 1. Installation
From the repository root in a Python `>=3.11` environment (tested on Python `3.14.6` with `mesa==3.5.5`):

```bash
pip install -e ".[dev]"
```

### 2. Run the Automated Test Suite
Verifies exact update equations, adversarial privacy invariance, limiting behaviors, seed reproducibility, `mesa.batch_run` parity, and Solara/model decoupling (`76 passed`):

```bash
python -m pytest -q
```

### 3. Run Controlled Experiments & Generate Figures
Run a fast 5-seed check into a custom directory, or run the full 20-seed benchmark suite into `results/`:

```bash
# Fast 5-seed verification
python scripts/run_experiments.py --quick --output-dir _tmp_results

# Full 20-seed suite (produces 12 CSVs and 8 PNG figures in results/)
python scripts/run_experiments.py --full
```

### 4. Launch the Interactive Solara Visualization
```bash
solara run src/hidden_dissent/viz.py
```

> **Important Note on Visual Observability:** The main network canvas (`SpaceRenderer`) colors nodes strictly by observable `public_expression` and sizes them by `influence_weight`. A separate scatter/histogram component is explicitly labeled **"Observer Diagnostic Only — Private Beliefs Are Unobservable to Agents"**—showing $b_i(t)$ to the human researcher without implying agents can observe one another's private beliefs.

---

## Benchmark Scenarios & Key 20-Seed Takeaways

| Scenario | Core Setup | Final $\bar{b}_T$ | Final $\bar{e}_T$ | Gap $G_T$ | Hidden Dissent |
|---|---|---:|---:|---:|---:|
| `info_only` | $\lambda_{\text{soc}}=0, c=0, \eta=0.25, q=0.85, v_{\text{true}}=0.20$ | 0.401 | 0.401 | 0.000 | 0.0% |
| `social_influence` | $\eta=0, c=0, \lambda_{\text{soc}}=0.60, \varepsilon=0.40$ | 0.491 | 0.491 | 0.000 | 0.0% |
| `conformity_dissent` | $\eta=0, c=3.0, \gamma=4.0, \bar{b}_0=0.32, \bar{e}_0=0.85$ | 0.345 | 0.835 | 0.490 | 80.7% |
| `combined` | Evidence ($\eta=0.20, q=0.85$) + conformity ($c=2.5, \gamma=4.0$) | 0.230 | 0.775 | 0.545 | 99.8% |
| `institutional_shock` | Cost drop ($c_i \times 0.25$) at step $T=30$ | 0.225 | 0.129 | 0.096 | 0.0% |
| `institutional_shock_rewire` | 30% observable edge rewiring at step $T=30$ | 0.271 | 0.816 | 0.544 | 97.2% |

Key simulation takeaways from the 20-seed computational sweeps (`results/`):
- **Linear vs. Nonlinear Conformity:** At $\gamma = 1.0$, high and low initial expression branches collapse to the same steady state (`hysteresis_area` $= 0.000014$, hidden dissent $= 0.0\%$). At $\gamma = 4.0$, independent branches exhibit wide hysteresis (`hysteresis_area` $= 2.098$), with Sarle's bimodality coefficient peaking at $0.997$ ($> 5/9$) and susceptibility at $\chi = 1.434$ near $c = 1.5$.
- **Cost Shock vs. Rewiring Shock:** Cutting dissent cost collapses pluralistic ignorance (`max_cascade_velocity` $= 0.230$), whereas rewiring edges toward similar *public* expressions preserves the false consensus (`0.816`) because dissidents remain indistinguishable externally.
- **Informational Conformity:** When bounded confidence is wide ($\varepsilon = 1.0$) and social influence is strong ($\lambda_{\text{soc}} = 1.0$), false public consensus gradually pulls private beliefs upward to $0.635$.

---

## Limitations and AI Use Disclosure

- **Stylized Theoretical Model:** Parameters (`dissent_cost`, `norm_nonlinearity`, `signal_quality`) are dimensionless modeling quantities, not calibrated to historical or survey data. Simulation outputs demonstrate **logical sufficiency** within the model's rules, not empirical proof. Agents optimize myopically without strategic foresight, inverse inference over neighbors' falsification, or endogenous secondary enforcement.
- **Transparency & Academic Integrity:** See [`CONTRIBUTIONS_AND_AI_USE.md`](CONTRIBUTIONS_AND_AI_USE.md) for a full record of human design decisions, AI-assisted scaffolding/drafting workflows, verification checks, and ethical guidelines for independent study and SFI applications.
