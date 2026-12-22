# Contributions and AI Use Record

This document records how *Hidden Dissent, Visible Consensus* was designed, implemented, verified, and documented, including where AI-assisted tools were used and what human verification and academic-integrity boundaries govern the work—particularly in the context of independent study and Santa Fe Institute (SFI) Undergraduate Complexity Research (UCR) applications.

---

## 1. Human Authorship and Core Research Design Decisions

The scientific framing, scope, and design constraints of the project originate from the student author's independent study goals as a second-year Data Science and Business Analytics undergraduate:

- **Research Problem & Conceptual Framing:** Choosing to bridge DeGroot / Friedkin–Johnsen opinion dynamics, Hegselmann–Krause bounded confidence, multi-hop signal diffusion, and Timur Kuran's preference falsification inside one minimal model that enforces strict non-observability of private beliefs.
- **Key Modeling Choices (`docs/model_specification.md` Section 8):**
  - Separating the bounded-confidence attention set $\mathcal{A}_i(t)$ (for private persuasion) from the full local neighborhood $\mathcal{N}(i)$ (for reputational conformity).
  - Selecting continuous $[0, 1]$ states and `convex_fj` as the canonical belief rule while keeping `bayesian_log_odds` as an explicit ablation baseline.
  - Using a smooth Hill-type norm-salience curve $g_\gamma(m)$ so linear conformity ($\gamma = 1$) and nonlinear bistable thresholds ($\gamma > 1$) share one parametric form.
  - Parameterizing `homophilic_sbm` with $(1 \pm h)$ scaling to keep expected average degree roughly constant as segregation increases.
  - Requiring strict decoupling between the scientific model (`src/hidden_dissent/model.py`), batch experiments (`experiments.py`), and interactive Solara dashboard (`viz.py`).
- **Epistemic Discipline:** Insisting that dimensionless model outputs be treated strictly as logical sufficiency tests of the specified mechanisms—not empirical proof or calibrated forecasts—and testing apparent tipping points against a $\gamma = 1$ linear baseline, hysteresis loops, and cross-seed bimodality.

---

## 2. AI-Assisted Workflows Used in Creating the Project

AI coding and research assistants were used as collaborative productivity tools across well-defined engineering and drafting tasks, subject to direct inspection and automated verification:

1. **Literature Verification & Synthesis (`docs/literature_review.md`):**
   - Assisted with organizing the comparative synthesis across the 18 verified works (DeGroot 1974; Friedkin & Johnsen 1990, 1999; Deffuant et al. 2000; Hegselmann & Krause 2002; Axelrod 1997; Kuran 1989, 1991, 1995; Asch 1951; Granovetter 1978; Centola et al. 2005; Banerjee 1992; Bikhchandani et al. 1992; Acemoglu et al. 2011; McPherson et al. 2001; Watts & Strogatz 1998; Barabási & Albert 1999).
   - Every author, year, venue, and specific claim was checked against verified bibliographic records, and exploratory choices were explicitly separated from literature-supported assumptions.
2. **Code Scaffolding & Mesa 3.5 Implementation (`src/hidden_dissent/`, `scripts/`):**
   - Assisted with drafting the modular Mesa 3.5.5 package (`config.py`, `network.py`, `agent.py`, `model.py`, `metrics.py`, `experiments.py`, `analysis.py`, `viz.py`) and CLI runner (`scripts/run_experiments.py`), including Mesa 3.5 `CellAgent`/`Network` conventions and the `_SolaraHiddenDissentModel` Reset adapter.
3. **Automated Test Suite (`tests/*.py`):**
   - Assisted with writing unit, limiting-behavior, reproducibility, decoupling, and adversarial privacy-invariance tests (`test_math_updates.py`, `test_limits_and_edges.py`, `test_reproducibility.py`, `test_network_and_scenarios.py`, `test_viz_decoupling.py`).
4. **Learning Package, Documentation & Application Drafting (`docs/`):**
   - Assisted with drafting the conceptual learning guide, equation-by-equation and file-by-file walkthrough, Socratic practice tracks, and structured drafts for Version A and Version B of the SFI UCR research statements, alongside researching official SFI UCR guidelines via web search.

---

## 3. Verification Practices (How Correctness Was Checked)

No AI-generated equation, code module, or citation was accepted on trust alone. Verification relied on concrete, reproducible checks:

- **Hand-Calculated Equation Tests:** `tests/test_math_updates.py` checks `OpinionAgent.compute_next_state` against explicit hand-derived values for both `convex_fj` and `bayesian_log_odds`, including zero-weight short-circuiting at $\{0, 1\}$ boundaries and `norm_salience` values.
- **Adversarial Privacy-Invariance & Order-Invariance Tests:** `test_adversarial_privacy_invariance` scrambles neighbors' `private_belief` and `initial_belief` while holding `public_expression` and `rng` fixed, verifying bit-for-bit identical outcomes (`abs=0.0`). `test_network_rewire_shock_preserves_state_and_is_privacy_invariant` verifies the same invariant for edge rewiring. `test_synchronous_two_phase_agent_order_invariance` confirms reversed agent iteration produces bit-for-bit identical states.
- **Limiting-Case & Reproducibility Suites:** `tests/test_limits_and_edges.py` and `tests/test_reproducibility.py` verify $c_i = 0$, $\lambda_{\text{soc}} = 0$, $\eta = 0$ / $\lambda_{\text{info}} = 0$, $\lambda_{\text{anchor}} = 1$, isolated singletons, $N = 1$, `SimulationConfig` bounds validation, and exact parity between `mesa.batch_run` and standalone runs.
- **Decoupling Checks:** `tests/test_viz_decoupling.py` inspects fresh Python subprocess imports and the AST of `viz.py` to guarantee `HiddenDissentModel` never imports `solara` and `viz.py` never runs batch sweeps on import.
- **Prose & Word-Count Audits:** All SFI statement sections in `docs/sfi_research_statements.md` were checked programmatically for exact word counts, reviewed for authentic undergraduate voice, and stripped of inflated claims.

---

## 4. Ethical & Academic Integrity Guidelines (SFI Applications and Independent Study)

Using AI tools responsibly in academic work and fellowship applications requires strict honesty about authorship, understanding, and what external reviewers are evaluating:

1. **No Unchecked Submission of AI-Drafted Statements:** The SFI UCR statements in `docs/sfi_research_statements.md` are **working drafts and structural templates**. Before submitting any application to the Santa Fe Institute, the applicant must personally review, revise, and own every sentence so the final statement reflects only ideas, experiences, and prose the applicant genuinely stands behind.
2. **Demonstrable Personal Mastery:** Every equation in `docs/model_specification.md` and every line of `src/hidden_dissent/` should be understood well enough to derive, debug, or critique live without assistance—which is why `docs/learning_guide.md`, `docs/walkthrough.md`, and `docs/socratic_practice.md` are included as active study tools rather than passive documentation.
3. **Truthful Representation of Project Status:** Version A and Version B are kept strictly separate so the applicant never presents proposed ideas as finished results, nor finished prototype code as empirically validated social science.
4. **Full Attribution & Compliance with Application Rules:** When discussing this repository in interviews, CVs, or coursework, AI assistance in software scaffolding and drafting should be disclosed openly in line with institutional and program policies, and SFI UCR's policy against contacting mentors prior to admission must be respected.
