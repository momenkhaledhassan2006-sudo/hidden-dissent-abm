# Literature Review: Private Beliefs, Public Expression, and Social Change

Groups often appear far more unanimous from the outside than they are in private. A committee may vote unanimously while most members harbor doubts; an authoritarian electorate may applaud policies that citizens criticize behind closed doors; an online community may enforce a norm that few individuals endorse when surveyed anonymously. Understanding how apparent consensus persists—and why it sometimes collapses unexpectedly—requires bringing together three research traditions that are usually studied separately: models of belief updating on networks, models of information diffusion and social learning, and models of social conformity and preference falsification.

This review surveys the core literature across those traditions, compares their mechanisms and structural assumptions, and locates our agent-based model (*Hidden Dissent, Visible Consensus*) as a focused computational synthesis rather than a new theoretical paradigm.

---

## 1. Opinion Dynamics and Linear Social Influence

Formal models of opinion dynamics begin with the question of how repeated interpersonal communication reshapes individual judgments. In **DeGroot (1974)**, agents hold continuous opinions and update them synchronously by taking a fixed, weighted average of their neighbors' current opinions—a non-Bayesian Markov pooling rule. When the interaction network is strongly connected and aperiodic (for example, when agents retain positive self-weight), repeated averaging drives the population to global consensus. That mathematical convergence is clean, yet it predicts an outcome that rarely holds in political or cultural life: the elimination of all persistent disagreement.

**Friedkin and Johnsen (1990, 1999)** resolved part of that limitation by introducing persistent anchoring (or stubbornness). Rather than letting initial views wash out completely under social averaging, each agent places a fixed weight on its own initial or inherent disposition alongside the weighted opinions of network neighbors. Because agents remain partially tethered to their starting positions, the Friedkin–Johnsen (FJ) model converges to an equilibrium of settled disagreement rather than global unanimity, with opinion dispersion shaped jointly by network structure and stubbornness weights.

Both DeGroot and Friedkin–Johnsen provide indispensable baselines for linear belief pooling, and our model's canonical belief rule directly adopts FJ anchoring ($w_{\text{anchor}} = \lambda_{\text{anchor}}$ on $b_i(0)$ and $w_{\text{self}} = 1 - \lambda_{\text{anchor}}$ on $b_i(t)$). Crucially, however, linear influence models treat an agent's expressed position as identical to its internal belief. They offer no mechanism for an agent to comply outwardly while dissenting inwardly, nor can they generate sudden shifts when conformity pressures relax.

---

## 2. Bounded Confidence and Selective Attention

A second mechanism that prevents universal consensus is selective attention. Rather than averaging over every neighbor regardless of disagreement, people often discount views that fall too far outside what they already find plausible.

**Deffuant, Neau, Amblard, and Weisbuch (2000)** formalized this idea in an asynchronous pairwise bounded-confidence model: two randomly chosen agents compromise toward each other only when the distance between their opinions lies below a confidence radius $\varepsilon$. Depending on $\varepsilon$, the population settles into global consensus (large $\varepsilon$), polarization into two camps, or multi-cluster fragmentation (small $\varepsilon$). **Hegselmann and Krause (2002)** developed the synchronous counterpart, in which each agent updates its opinion by averaging over *all* neighbors within its current confidence interval $[x_i - \varepsilon, x_i + \varepsilon]$. Their analysis systematized how the threshold $\varepsilon$ partitions the parameter space into consensus, polarization, and fragmentation regimes.

Bounded-confidence models explain how disagreement can self-organize into distinct clusters even without stubbornness weights. Yet classic Deffuant and Hegselmann–Krause formulations share two simplifying assumptions that break down when social pressure is present. First, they assume agents directly observe each other's true internal states $x_j(t)$ when deciding whom to listen to. In our model, agents cannot inspect a neighbor's private belief $b_j(t)$; selective attention operates instead on $|e_j(t) - b_i(t)| \le \varepsilon$, comparing a neighbor's *public* expression against one's own private belief. Second, bounded confidence alone does not distinguish between ignoring a peer's argument privately and yielding to that peer's social sanction publicly. An employee may dismiss a colleague's stated view as implausible ($\lvert e_j - b_i \rvert > \varepsilon$) while still feeling reputational pressure from the wider office majority $\mathcal{N}(i)$.

---

## 3. Homophily and Cultural/Structural Differentiation

Even before agents update their opinions, social networks are rarely mixed at random. **McPherson, Smith-Lovin, and Cook (2001)** synthesized decades of sociological evidence showing that "birds of a feather flock together": ties form disproportionately between people who share demographics, status, values, or organizational contexts. That structural sorting—homophily—limits the diversity of signals an individual receives and reinforces local echo chambers.

**Axelrod (1997)** demonstrated computationally how homophily produces global polarization out of purely local convergence. In Axelrod's cultural dissemination model, agents hold vectors of discrete cultural traits, and the probability that two neighbors interact is proportional to their existing trait overlap. Interaction makes neighbors more similar, which raises future interaction rates, yet once two adjacent groups share zero overlapping traits, interaction ceases altogether. The result is stable regional diversity without any explicit out-group hostility.

Our model incorporates structural homophily in two ways while preserving strict belief privacy. First, its `homophilic_sbm` topology uses a two-block stochastic block model parameterized by $h \in [0, 1]$ so that intra-block tie probability scales as $p_{\text{in}} = \min(1, p_{\text{avg}}(1 + h))$ and inter-block tie probability falls as $p_{\text{out}} = p_{\text{avg}}(1 - h)$, keeping average degree roughly constant as segregation intensifies. Second, when the model simulates network rewiring during an institutional shock, agents rewire toward non-neighbors whose *public expressions* $e_v(t)$ are closest to their own $e_u(t)$—never toward similar *private beliefs* $b_v(t)$, which remain unobservable.

---

## 4. Network Structure and Unequal Visibility

How quickly a belief or norm spreads—and whether an outlying faction stays sheltered—depends heavily on graph topology and unequal influence. **Watts and Strogatz (1998)** showed that rewiring a small fraction of edges in a regular lattice creates "small-world" networks combining high local clustering with short global path lengths. High clustering allows localized norms or minority pockets to reinforce one another, while short path lengths allow external news or behavioral cascades to traverse the entire population in a few steps.

**Barabási and Albert (1999)** highlighted a different structural feature of empirical networks: growth and preferential attachment generate scale-free topologies with heavy-tailed degree distributions dominated by hubs. Hubs dramatically shorten communication paths and amplify whatever signal or norm they carry, making average behavior sensitive to which nodes are seeded or coerced.

In real social settings, visibility and persuasion weight are not always identical to topological degree—a well-connected person may be noisy, while a quiet specialist may carry high credibility. To separate structural position from personal prominence, our model pairs four topologies (`erdos_renyi`, `watts_strogatz`, `barabasi_albert`, and `homophilic_sbm`) with explicit influence weights $w_i$ (`uniform`, `degree`, or `lognormal`), enabling controlled tests of whether unequal visibility accelerates conformity traps or aids counter-evidence diffusion.

---

## 5. Information Diffusion and Observational/Bayesian Social Learning

Opinion and conformity models often leave out the outside world: whether a belief is actually supported by incoming evidence. Economic models of observational learning focus directly on that question and uncover a striking vulnerability.

**Banerjee (1992)** modeled sequential decision-makers who each receive a private signal about the true state of the world and observe the public actions of predecessors. Even when every actor is Bayesian and rational, an individual whose private signal favors option A may rationally discard it and copy option B if enough predecessors already chose B. **Bikhchandani, Hirshleifer, and Welch (1992)** formalized this phenomenon as an *informational cascade*: once early public actions trigger herding, subsequent actors' choices cease to reveal their private information, leaving the aggregate outcome both inefficient and brittle—vulnerable to flipping abruptly if a small public shock arrives.

**Acemoglu, Dahleh, Lobel, and Ozdaglar (2011)** extended sequential Bayesian learning from a global line to general social networks where agents observe only a subset of peers. They proved that asymptotic learning—converging to the true state—holds when private signals have unbounded strength under expanding neighborhood observations, whereas asymptotic learning generally fails when private beliefs are bounded, allowing persistent herd errors in pockets of the graph.

These Bayesian learning models illuminate why public actions fail to aggregate private knowledge, yet they typically assume agents act solely to maximize payoff from matching the true state, without facing reputational sanctions for disagreeing with peers. Our model bridges these traditions by diffusing noisy signals about a ground-truth state $v_{\text{true}}$ across network edges with per-hop transmission probability $p_{\text{tx}}$ and credibility decay $\delta_{\text{hop}}$. It also implements both a convex Friedkin–Johnsen evidence weight (`convex_fj`) and a bounded log-odds belief update (`bayesian_log_odds`) so that linear pooling and Bayesian-style log-odds updating can be compared directly under the same conformity pressures.

---

## 6. Social Conformity, Thresholds, Pluralistic Ignorance, and Preference Falsification

The mechanism at the core of *Hidden Dissent, Visible Consensus* comes from social psychology, threshold sociology, and political economy.

In **Asch (1951)**, laboratory subjects faced a simple visual line-comparison task surrounded by confederates who unanimously gave an obviously wrong answer. Roughly a third of responses conformed to the false majority, demonstrating that normative group pressure can induce public endorsement of claims an individual privately recognizes as false.

**Granovetter (1978)** moved from small-group experiments to population-level collective action. In Granovetter's threshold model, each individual chooses whether to join a collective action (such as a riot or protest) once the fraction of peers already participating reaches that individual's personal threshold. Crucially, two populations with the exact same *mean* threshold can produce completely opposite macro outcomes depending on the *distribution* of thresholds—specifically whether enough low-threshold instigators exist to start a chain reaction across intermediate thresholds.

**Centola, Willer, and Macy (2005)** connected threshold dynamics to *pluralistic ignorance*—a state where a majority privately rejects a norm while believing everyone else supports it. In their computational model ("The Emperor's Dilemma"), unpopular norms become self-enforcing when individuals publicly comply to avoid punishment and engage in secondary enforcement (sanctioning non-compliers to prove their own loyalty). Local network clustering plays a decisive role: dense clusters can sustain a small core of true believers or shielded dissidents, altering whether false norms lock in or unravel.

**Kuran (1989, 1991, 1995)** gave this dynamic its canonical analytical vocabulary in political economy: *preference falsification*. Kuran explicitly separates an agent's *private preference* from its *publicly expressed preference*. Expressing one's true view yields expressive (integrity) utility, whereas deviating from the perceived public consensus incurs reputational or political cost. When dissent costs are high enough, citizens who privately dislike a regime or policy nevertheless voice support. That widespread falsification creates two deceptive consequences: first, observers (and citizens themselves) underestimate latent opposition; second, an apparently rock-solid consensus can collapse overnight into a "prairie fire" cascade once a modest external shock, falling repression cost, or drop in compliance shifts enough individuals across their public expression thresholds (as Kuran argued occurred in the 1989 East European revolutions).

---

## 7. Comparative Literature Table

| Tradition & Key Works | Core Mechanism | Belief vs. Expression Separation | Network / Attention Structure | Typical Regime / Outcome | Key Limitation / Gap Addressed Here |
|---|---|---|---|---|---|
| **Linear Social Influence**<br>DeGroot (1974); Friedkin & Johnsen (1990, 1999) | Weighted Markov averaging; FJ adds anchoring to initial opinion $b_i(0)$ | None ($e_i = b_i$) | Fixed weighted directed/undirected graph | Global consensus (DeGroot) or equilibrium disagreement (FJ) | Cannot represent hidden dissent, pluralistic ignorance, or sudden conformity cascades |
| **Bounded Confidence**<br>Deffuant et al. (2000); Hegselmann & Krause (2002) | Averaging restricted to peers within confidence radius $\varepsilon$ | None ($e_i = b_i$) | Complete or spatial graph; attention filtered by $\lvert x_j - x_i \rvert \le \varepsilon$ | Consensus, bipolarization, or multi-cluster fragmentation | Assumes agents directly observe internal opinions and ignores reputational pressure from out-of-radius peers |
| **Homophily & Cultural Differentiation**<br>Axelrod (1997); McPherson et al. (2001) | Similarity increases interaction probability, which reinforces similarity | None (observable cultural traits) | Lattice or homophilic social ties | Local convergence alongside persistent global polarization | Does not model incoming external evidence or mismatch between outward conformity and inward doubt |
| **Network Topology & Hubs**<br>Watts & Strogatz (1998); Barabási & Albert (1999) | Small-world rewiring (clustering + short paths); preferential attachment hubs | N/A (structural substrates) | Small-world lattices; heavy-tailed scale-free graphs | Rapid global reach vs. locally clustered reinforcement | Topology alone does not determine belief–expression divergence without specifying micro-level behavioral rules |
| **Observational & Bayesian Learning**<br>Banerjee (1992); BHW (1992); Acemoglu et al. (2011) | Rational updating from private signals and predecessors' public actions | Partial (actions are public, signals private, though no reputational penalty) | Sequential line or general social networks | Informational cascades; learning fails under bounded beliefs | Assumes purely informational motives; omits social sanctioning and continuous belief-anchoring trade-offs |
| **Conformity, Thresholds & Preference Falsification**<br>Asch (1951); Granovetter (1978); Centola et al. (2005); Kuran (1989, 1991, 1995) | Trade-off between integrity utility and reputational cost; threshold cascades; secondary enforcement | **Explicit** (private preference vs. public expression/compliance) | Mean-field, threshold distributions, or clustered lattices | Pluralistic ignorance, bistability, hysteresis, unanticipated "prairie fire" cascades | Often uses binary actions, omits bounded-confidence belief filtering, or lacks dynamic multi-hop external evidence diffusion |
| **Our Synthesis**<br>*Hidden Dissent, Visible Consensus* | FJ-anchored bounded-confidence belief update + multi-hop signal diffusion + nonlinear Kuran expression best response | **Strict** ($b_i(t)$ unobservable; only $e_j(t)$ and edge signals observed) | ER, WS, BA, and homophilic SBM; selective $\varepsilon$-attention for belief vs. full $\mathcal{N}(i)$ pressure for expression | Stable pluralistic ignorance, evidence-driven persuasion, or bistable cascade tipping under institutional/network shocks | Deliberately stylized; not calibrated to empirical surveys or strategic forward-looking game play |

---

## 8. Honest Positioning: What Our Model Synthesizes and What It Does Not Claim

Academic clarity requires stating plainly what a model contributes and where its boundaries lie. *Hidden Dissent, Visible Consensus* does **not** propose a new grand theory of social behavior, nor does it claim to discover an unknown psychological mechanism. Every major ingredient comes from established work:

1. **Private belief anchoring and inertia** come from Friedkin and Johnsen (1990, 1999) and DeGroot (1974).
2. **Selective attention** over disagreement comes from bounded-confidence models (Deffuant et al., 2000; Hegselmann & Krause, 2002), adapted so agents filter neighbors' *public expressions* rather than unobservable private beliefs.
3. **External evidence and credibility weighting** draw on social-learning questions from Banerjee (1992), Bikhchandani et al. (1992), and Acemoglu et al. (2011), pairing a convex Friedkin–Johnsen baseline with a log-odds Bayesian-style alternative.
4. **Public preference falsification and nonlinear tipping** draw directly on Asch (1951), Granovetter (1978), Centola et al. (2005), and Kuran (1989, 1991, 1995), implemented on Watts–Strogatz, Barabási–Albert, Erdős–Rényi, and homophilic stochastic block networks (Watts & Strogatz, 1998; Barabási & Albert, 1999; McPherson et al., 2001).

The specific contribution of the project is a **clean, minimal synthesis** in Mesa 3.5 that enforces the privacy invariant ($b_j(t)$ is never visible to agent $i \neq j$) across all mechanisms simultaneously. By placing belief updating, multi-hop evidence diffusion, network homophily, and nonlinear conformity inside a single tractable specification, the model lets us run controlled ablations—such as disabling social influence ($\lambda_{\text{soc}} = 0$), removing dissent costs ($c_i = 0$), suppressing new information ($\eta = 0$), or comparing linear conformity ($\gamma = 1$) against nonlinear threshold salience ($\gamma > 1$)—to isolate when hidden dissent stays trapped and when it breaks into the open.

Equally important are the things this model **does not** do or establish:
- **No empirical calibration or forecasting:** Parameters such as `dissent_cost`, `norm_nonlinearity`, and `signal_quality` are dimensionless modeling quantities, not fitted to survey responses, social-media traces, or historical datasets. Simulation outcomes demonstrate logical sufficiency within the model's rules, not empirical proof about any historical revolution or real-world community.
- **No strategic foresight or inverse Bayesian inference:** Agents respond myopically to current neighbor expressions $\bar{e}_i^{\text{norm}}(t)$ and received signal packets; they do not play multi-period strategic games, coordinate coalitions secretly, or invert neighbors' public statements to infer how much those neighbors are falsifying.
- **No secondary sanctioning enforcement dynamics:** Unlike Centola et al. (2005), where agents can vary in their willingness to punish non-compliers, conformity cost $c_i(t)$ here is an agent-level parameter modified only by initialization variance or an exogenous institutional shock.

---

## 9. Literature-Supported Assumptions vs. Exploratory Modeling Choices

To keep theoretical grounding distinct from implementation choices, the table below classifies the model's core structural variables and mechanisms as defined in the mathematical specification.

| Model Element | Role in Specification | Grounding Classification | Rationale & Reference Link |
|---|---|---|---|
| **Private belief $b_i(t) \in [0, 1]$ vs. public expression $e_i(t) \in [0, 1]$** | Separates internal state (never observed by peers) from outward stance (observed by $\mathcal{N}(i)$) | **Literature-supported** (continuous $[0,1]$ scale is an exploratory simplification) | Core private/public distinction from Kuran (1989, 1995) and Asch (1951); continuous $[0,1]$ follows DeGroot (1974) rather than Kuran's or Centola et al.'s binary choices so partial compromise and gradual drift can be measured cleanly |
| **Initial anchoring $b_i(0)$ & stubbornness $\lambda_{\text{anchor}}$** | Keeps private beliefs tethered to inherent disposition alongside $w_{\text{self}} = 1 - \lambda_{\text{anchor}}$ | **Literature-supported** | Directly implements Friedkin & Johnsen (1990, 1999) |
| **Bounded-confidence radius $\varepsilon$ on $\lvert e_j(t) - b_i(t) \rvert$** | Filters which neighbors enter $\mathcal{A}_i(t)$ for private belief updating | **Literature-supported mechanism; exploratory observability coupling** | Confidence threshold follows Hegselmann & Krause (2002) and Deffuant et al. (2000); applying it to $e_j(t)$ rather than $b_j(t)$ is required by strict belief non-observability |
| **Two belief-update modes (`convex_fj` vs. `bayesian_log_odds`)** | Compares linear-convex opinion pooling against clipped log-odds evidence pooling | **Literature-supported baselines** | Reflects the DeGroot/FJ tradition versus bounded Bayesian log-odds updating (Acemoglu et al., 2011) |
| **Quadratic compromise utility yielding $e_i(t+1) = \frac{b_i(t+1) + c_i(t)g_\gamma(\bar{e}_i^{\text{norm}}(t))}{1 + c_i(t)}$** | Closed-form trade-off between expressive integrity and conformity cost $c_i(t)$ | **Literature-supported trade-off; exploratory functional form** | Captures Kuran's (1995) expressive vs. reputational utility trade-off in continuous form with an exact analytic best response |
| **Nonlinear norm-salience map $g_\gamma(m) = \frac{m^\gamma}{m^\gamma + (1-m)^\gamma}$** | Controls linear ($\gamma=1$) vs. S-shaped majority amplification ($\gamma > 1$) | **Exploratory synthesis** | Smooth functional bridge between linear conformity ($\gamma=1$) and threshold/bistable dynamics in Granovetter (1978), Centola et al. (2005), and Kuran (1989) |
| **Multi-hop BFS packet diffusion ($\eta, q, v_{\text{true}}, p_{\text{tx}}, \delta_{\text{hop}}, L_{\text{ttl}}$)** | Injects noisy signals around $v_{\text{true}}$ and decays quality per hop without loops | **Exploratory network diffusion** | Operationalizes noisy private/external information (Bikhchandani et al., 1992; Acemoglu et al., 2011) across multi-hop network paths with explicit quality attenuation |
| **Network families & influence weights $w_i$** | Compares ER, WS, BA, and two-block homophilic SBM with uniform, degree, or lognormal weights | **Literature-supported topologies; exploratory SBM/weight parameterization** | WS (1998), BA (1999), and homophily (McPherson et al., 2001; Axelrod, 1997) are standard; the symmetric $(1 \pm h)$ SBM parameterization preserves degree $k$ across $h$ for clean comparisons |
| **Institutional & rewiring shocks ($T_{\text{shock}}$)** | Multiplies $c_i(t)$ or rewires edges toward similar $e_v(t)$ | **Exploratory scenario mechanism** | Models Kuran's (1991) exogenous drop in repression/dissent cost and McPherson et al.'s (2001) sorting under strict non-observability of $b_i(t)$ |

---

## 10. Verified Reference List

All citations below have been checked directly against verified bibliographic metadata and the exact claims established in each work:

1. Acemoglu, D., Dahleh, M. A., Lobel, I., & Ozdaglar, A. (2011). Bayesian learning in social networks. *The Review of Economic Studies*, 78(4), 1201–1236.
2. Asch, S. E. (1951). Effects of group pressure upon the modification and distortion of judgment. In H. Guetzkow (Ed.), *Groups, Leadership and Men* (pp. 177–190). Carnegie Press.
3. Axelrod, R. (1997). The dissemination of culture: A model with local convergence and global polarization. *Journal of Conflict Resolution*, 41(2), 203–226.
4. Banerjee, A. V. (1992). A simple model of herd behavior. *The Quarterly Journal of Economics*, 107(3), 797–817.
5. Barabási, A.-L., & Albert, R. (1999). Emergence of scaling in random networks. *Science*, 286(5439), 509–512.
6. Bikhchandani, S., Hirshleifer, D., & Welch, I. (1992). A theory of fads, fashion, custom, and cultural change as informational cascades. *Journal of Political Economy*, 100(5), 992–1026.
7. Centola, D., Willer, R., & Macy, M. (2005). The Emperor's Dilemma: A computational model of self-enforcing norms. *American Journal of Sociology*, 110(4), 1009–1040.
8. Deffuant, G., Neau, D., Amblard, F., & Weisbuch, G. (2000). Mixing beliefs among interacting agents. *Advances in Complex Systems*, 3(1–4), 87–98.
9. DeGroot, M. H. (1974). Reaching a consensus. *Journal of the American Statistical Association*, 69(345), 118–121.
10. Friedkin, N. E., & Johnsen, E. C. (1990). Social influence and opinions. *The Journal of Mathematical Sociology*, 15(3–4), 193–205.
11. Friedkin, N. E., & Johnsen, E. C. (1999). Social influence networks and opinion change. *Advances in Group Processes*, 16, 1–29.
12. Granovetter, M. (1978). Threshold models of collective behavior. *American Journal of Sociology*, 83(6), 1420–1443.
13. Hegselmann, R., & Krause, U. (2002). Opinion dynamics and bounded confidence: Models, analysis and simulation. *Journal of Artificial Societies and Social Simulation (JASSS)*, 5(3), 2.
14. Kuran, T. (1989). Sparks and prairie fires: A theory of unanticipated political revolution. *Public Choice*, 61(1), 41–74.
15. Kuran, T. (1991). Now out of never: The element of surprise in the East European revolution of 1989. *World Politics*, 44(1), 7–48.
16. Kuran, T. (1995). *Private Truths, Public Lies: The Social Consequences of Preference Falsification*. Harvard University Press.
17. McPherson, M., Smith-Lovin, L., & Cook, J. M. (2001). Birds of a feather: Homophily in social networks. *Annual Review of Sociology*, 27, 415–444.
18. Watts, D. J., & Strogatz, S. H. (1998). Collective dynamics of 'small-world' networks. *Nature*, 393(6684), 440–442.
