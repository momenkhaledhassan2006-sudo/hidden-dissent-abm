# Research Question and Scientific Framing

## 1. Motivation

In many groups, people publicly express agreement with a norm or consensus while privately doubting or rejecting it. Everyday examples include committees that vote unanimously despite internal reservations, organizations where employees endorse management claims they privately question, and communities where visible conformity masks widespread skepticism.

Standard computational models of opinion dynamics typically assume that an agent's outward statement is identical to its internal belief. When private beliefs and public expressions are separated, three distinct questions arise:

1. **Influence heterogeneity:** Do differences in personal attributes (such as age or topic-specific experience), network position, interpersonal trust, and relationship strength alter who persuades whom privately versus who enforces outward conformity?
2. **Information versus social acceptance:** When factual signals spread over social ties, when does objective accuracy change beliefs, and when do low interpersonal trust, strong local conformity, or weak inter-group bridges block learning?
3. **Emergence, persistence, and collapse:** Can heterogeneous influence and social costs *generate* widespread hidden dissent from initially aligned beliefs and expressions, or do they primarily *sustain* pre-existing discrepancies until institutional sanctions or information structures change?

---

## 2. Overarching Question and Three Connected Research Questions

**Overarching Question:**  
*Under strict non-observability of private beliefs, how do synthetic source attributes (`topic_experience_score`, `age_percentile`), directed interpersonal trust, symmetric relationship strength, network position, and decoupled information reliability interact to govern when private beliefs and public expressions diverge, persist, or shift?*

This overarching question is investigated through three connected sub-questions implemented within a single model (`HiddenDissentModel`):

1. **RQ1 (Epistemic vs. Normative Influence Heterogeneity):**  
   How do differences in synthetic `age_percentile`, `topic_experience_score`, structural centrality, directed trust, and symmetric relationship strength differentially weight *epistemic* influence (private belief revision) versus *normative* influence (public conformity pressure), and when does this heterogeneity change belief convergence, estimation error, public expression concentration, or hidden dissent relative to an equal-influence baseline?

2. **RQ2 (Decoupled Information Diffusion, Trust, and Weak Ties):**  
   When information accuracy, source credibility, receiver trust, and tie-dependent transmission probability are separated, under what network and trust conditions do accurate signals fail to persuade untrusting receivers, and when do weak ties carry non-redundant information across segregated communities?

3. **RQ3 (Emergence, Persistence, and Transitions):**  
   Under what conditions (if any) can unequal influence, asymmetric information, and conformity costs *generate* hidden dissent from initially aligned states ($e_i(0) = b_i(0)$), versus merely *sustaining* pre-existing falsification until dissent costs, information access, community bridges, or influence distributions change?

A core design constraint across all three questions is **strict non-observability of private beliefs**: no agent $j \neq i$, no bounded-confidence filter, no signal-acceptance rule, and no network rewiring rule may read another agent's private belief $b_j(t)$. Agents observe only neighbors' public expressions $e_j(t)$ and transmitted information packets.

**Interpretation of Private Beliefs:** In scenarios where external signals about `true_state` ($v_{\text{true}} \in [0, 1]$) are active (`signal_rate > 0, info_weight > 0`), private beliefs $b_i(t)$ represent continuous **estimates of an underlying objective state**, and estimation accuracy is evaluated using `belief_mae` and `belief_rmse` against $v_{\text{true}}$. In pure-social scenarios without external evidence (`signal_rate = 0` or `info_weight = 0`, such as `social_influence` and `conformity_dissent`), $v_{\text{true}}$ is inactive and private beliefs represent **subjective attitudes** rather than estimates of an external reference.

---

## 3. Critical Assessment of the Research Question

Before accepting the project as a meaningful computational study, it is necessary to challenge whether it offers anything beyond a generic combination of existing opinion-dynamics rules.

### 3.1 Closest Existing Research

The model draws directly on four established literatures:

1. **Linear opinion pooling and anchoring:** DeGroot (1974) consensus averaging and Friedkin & Johnsen (1990, 1999) anchoring to initial opinions.
2. **Bounded-confidence selective attention:** Deffuant, Neau, Amblard & Weisbuch (2000) and Hegselmann & Krause (2002), adapted here so attention filters *public expressions* rather than unobservable private beliefs.
3. **Informational vs. normative influence and preference falsification:** Deutsch & Gerard's (1955) distinction between informational and normative social influence; Asch's (1951) conformity experiments; Granovetter's (1978) threshold models; Centola, Willer & Macy's (2005) computational study of pluralistic ignorance (*The Emperor's Dilemma*); and Kuran's (1989, 1991, 1995) theory of preference falsification and tipping.
4. **Source credibility, interpersonal trust, and weak ties:** Hovland, Janis & Kelley (1953) and Pornpitakpan (2004) on source credibility; Mayer, Davis & Schoorman (1995) on trustworthiness; Granovetter (1973) on weak ties; McPherson, Smith-Lovin & Cook (2001) on homophily; and Banerjee (1992), Bikhchandani, Hirshleifer & Welch (1992), and Acemoglu, Dahleh, Lobel & Ozdaglar (2011) on social learning.

### 3.2 What Is Generic vs. What Is Genuinely Worth Testing

| Element | Assessment |
|---|---|
| **Generic / predictable from individual components** | Combining Friedkin–Johnsen anchoring with Hegselmann–Krause bounded confidence and Kuran-style conformity costs is a synthesis of known rules rather than a new theory. Showing that an S-shaped Hill curve $g_\gamma$ ($\gamma > 1$) with high dissent cost $c$ produces hysteresis is a direct mathematical property of cubic/S-curve fixed points, and showing that cutting $c$ collapses public compliance is built directly into the best-response equation. In the earlier v1 version of this repository, initializing scenarios with $\bar{b}_0 = 0.32$ and $\bar{e}_0 = 0.85$ presupposed the private–public gap at $t=0$ rather than testing whether it can emerge. |
| **Genuinely uncertain & worth testing** | 1. **Emergence vs. persistence test:** Does hidden dissent actually emerge from aligned initial states ($e_i(0)=b_i(0)$) when heterogeneous influence, localized counter-evidence, and high dissent costs interact—or does it fail to emerge unless an asymmetric public norm already exists?<br>2. **Epistemic vs. normative separation:** When expertise and trust weight epistemic updating while closeness and centrality weight normative pressure, does influence heterogeneity meaningfully alter macro outcomes compared to uniform weights, or do softmax weights mostly redistribute influence locally without changing population averages?<br>3. **Decoupled trust and weak-tie bottlenecks:** When information accuracy, source credibility, receiver trust, and tie-strength forwarding are separated, how strongly do trust-gating and weak-tie transmission bottlenecks compete against objective signal accuracy? |

### 3.3 What This Model Can and Cannot Establish

- **What it can establish:**
  - Logical sufficiency and comparative statics within an explicit discrete-time dynamical system.
  - Whether separating epistemic vs. normative influence weights, trust vs. expertise, and weak-vs-strong ties alters convergence, emergence, persistence, and shock responses relative to an equal-influence baseline.
  - Which macro results are robust across topologies, population sizes, and functional forms, and which depend on arbitrary tuning choices (such as the steepness of $g_\gamma$).

- **What it cannot establish:**
  - Empirical prevalence of hidden dissent or pluralistic ignorance in real human populations.
  - Calibrated psychological constants (none of the model's numerical defaults are estimated from human data).
  - Causal claims about specific historical or political transitions.
  - Strategic equilibrium behavior: agents are myopic best-responders who neither infer that peers are falsifying nor coordinate coalitions strategically.

### 3.4 Scope Decision

Rather than expanding the model with additional demographic or cognitive variables, the revised design fixes a **minimal, interpretable specification** where every heterogeneity parameter can be set to zero to recover the uniform baseline identically, and where negative or negligible experimental effects (such as weak macro sensitivity to softmax influence weights alone or non-emergence of majority pluralistic ignorance under localized truth signals) are reported plainly alongside positive effects (such as trust-gating of accurate information and weak-tie bridging bottlenecks).
