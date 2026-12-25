# Legacy v1 Outputs (Commit `3bea4b4`) — Archived, Not Comparable to v2

These CSV files and PNG figures are archived verbatim from the initial v1 release of the project (git commit `3bea4b4` on `main`).

**Important Notice:** These outputs are **not comparable** to the revised v2 outputs in `results/data/` and `results/figures/` for several structural and scientific reasons:

1. **Pre-existing discrepancy in v1 scenarios:** v1 scenarios such as `conformity_dissent` and `combined` initialized private beliefs around `0.32` and public expressions around `0.85`, measuring persistence of an externally imposed gap rather than endogenous emergence from aligned states ($e_i(0) = b_i(0)$).
2. **Scalar vs. relationship-dependent influence:** v1 used a single global node weight (`uniform`, `degree`, `lognormal`) rather than separated epistemic ($\alpha^{\mathrm{ep}}_{j\to i}$) and normative ($\alpha^{\mathrm{norm}}_{j\to i}$) dyadic influence weights over age, topic experience, interpersonal trust, relationship strength, and centrality.
3. **Coupled signal quality:** v1's `signal_quality` simultaneously modified signal noise, transmission probability, and evidence weight, whereas v2 decouples `info_accuracy`, `base_source_credibility` / `credibility_experience_weight`, `info_trust_weight`, and `tx_relationship_weight`.
4. **Renamed rules and metrics:** v1 used `bayesian_log_odds` (renamed `weighted_logit_pooling` in v2) and `consensus_index` (renamed `public_expression_concentration` in v2).

Retained strictly for historical provenance.
