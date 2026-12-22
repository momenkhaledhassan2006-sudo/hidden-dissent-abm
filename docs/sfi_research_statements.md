# Santa Fe Institute (SFI) Undergraduate Complexity Research (UCR) Statements

---

## Verified SFI UCR Program Expectations

The Santa Fe Institute's **Undergraduate Complexity Research (UCR)** program is a 10-week residential summer fellowship at SFI's Cowan campus in Santa Fe, New Mexico, open to undergraduates across the natural, physical, social, mathematical, and computational sciences. Based on official SFI UCR application guidelines (`santafe.edu/engage/learn/programs/undergraduate-complexity-research`), reviewers evaluate statements with specific expectations in mind:

1. **How you think matters more than a long publication record:** SFI explicitly notes that prior formal research experience is not required. The committee looks for clear, logical problem framing—whether you can ask sharp open-ended questions about a complex system and propose a plausible, methodologically matched way to investigate them.
2. **Non-binding project ideas:** The research proposal in the application is used to gauge curiosity, analytical intuition, and fit; it does *not* lock you into a fixed summer project. Accepted students spend the first weeks meeting SFI researchers and collaboratively shaping a feasible 10-week project with mentors.
3. **Strict blind holistic review:** Applicants must **not** contact SFI researchers or program directors beforehand to pitch ideas; all evaluation runs through the official application portal (biographical/academic details, CV, transcripts, research statements, and one recommendation letter).
4. **Format & length discipline:** SFI asks for concise, focused writing—here structured as **Section 1** ($\le 1$ page, targeted at **450–500 words**) posing three concrete complexity-science questions and detailing the approach for one, and **Section 2** ($\le 0.5$ page, targeted at **200–250 words**) explaining why SFI's interdisciplinary community fits your intellectual goals.

---

## Version A: Proposed Research Approach

### Section 1: Research Questions and Proposed Approach (Proposed Study)

In my Data Science and Business Analytics coursework, most models start from a reassuring assumption: if you survey enough individuals or aggregate enough behavioral logs, the sample mean tells you where a population stands. Yet social systems repeatedly violate that logic. Committees vote unanimously even when members privately disagree, workplace norms persist despite widespread private skepticism, and seemingly rigid public consensuses sometimes unravel almost overnight. What fascinates me is not just that individuals self-censor, but how private doubt, incomplete information, and network structure interact to keep a hollow consensus stable—or push it past a tipping point.

To investigate that gap between observable behavior and hidden attitudes, I would like to explore three interrelated complexity-science questions:

1. **Private–Public Divergence:** When agents cannot observe each other's true beliefs and only hear public statements plus noisy external evidence, under what combinations of reputational dissent cost and selective attention does a population remain trapped in pluralistic ignorance rather than converging to the evidence?
2. **Network Topology, Homophily, and Influence Inequality:** Holding average connectivity constant, how do homophilic segregation, local clustering, and heavy-tailed visibility weights change whether counter-evidence breaks a false consensus or stays confined to isolated pockets?
3. **Threshold Nonlinearity vs. Institutional Shocks:** When an apparently stable consensus collapses abruptly after a drop in dissent penalties or a shift in network ties, is that collapse a genuinely nonlinear bifurcation with hysteresis, or merely a steep linear adjustment?

To investigate the **first question**, I propose building a minimal, modular agent-based model in Python and Mesa. Each agent on a network would carry two separate continuous state variables in $[0, 1]$: an **unobservable private belief** and an **observable public expression**. Private beliefs would update via a Friedkin–Johnsen anchored rule combining initial disposition, bounded-confidence attention over neighbors' *public* statements (never private beliefs), and credibility-weighted external signals diffusing across network edges. Public expression would then follow a myopic best-response trade-off between expressive integrity and reputational conformity, governed by a tunable dissent cost $c$ and a norm-salience exponent $\gamma \ge 1$ that smoothly interpolates between linear conformity ($\gamma = 1$) and S-shaped majority amplification ($\gamma > 1$).

This minimal design tests private–public divergence directly rather than assuming it. By running multi-seed sweeps across dissent cost $c$, confidence radius $\varepsilon$, and signal quality $q$, and initializing populations at opposing public starting points under identical private skepticism, I can map where evidence erodes falsification versus where conformity traps it—while verifying against a $\gamma = 1$ linear baseline that sustained pluralistic ignorance is driven by nonlinear norm salience rather than linear drift. Adding targeted ablations—disabling social influence, zeroing dissent costs, suppressing external evidence, or comparing linear opinion pooling against bounded log-odds updating—would isolate exactly which micro-level assumptions drive persistent hidden dissent and which are incidental artifacts of a single modeling choice.

### Section 2: Working Within SFI's Interdisciplinary Community

Studying Data Science and Business Analytics has given me practical grounding in probability, optimization, regression, and network data, yet classroom problems almost always treat individuals as independent rows in a table. Reading across disciplines—from Timur Kuran's political economy of preference falsification to DeGroot and Friedkin–Johnsen network influence models and Watts–Strogatz graph theory—convinced me that the questions I care about sit squarely between fields rather than inside any single major.

That is why SFI's Undergraduate Complexity Research community appeals to me so strongly. Rather than isolating computational modeling from social theory, SFI brings together economists, sociologists, physicists, and computer scientists who ask how micro-level rules generate macro-level surprises. In a traditional analytics internship, the goal is usually to optimize a fixed metric on clean historical data; at SFI, I want to learn how to critique my own modeling assumptions, test whether an apparent tipping point is an artifact of functional form, and refine questions through daily conversations with mentors and peers working on completely different complex systems. I also hope to contribute my programming and data-analysis habits to peers whose backgrounds lie more in theory or domain science, while learning sharper analytical standards from them in return. Whether my summer project extends opinion-dynamics networks or pivots toward a new problem shaped with an SFI mentor, I want to spend ten weeks learning how rigorous cross-disciplinary science actually happens.

---

## Version B: Ongoing Independent Project

### Section 1: Research Questions and Ongoing Investigation

In my Data Science and Business Analytics coursework, most predictive models assume that observable actions reflect underlying preferences closely enough for aggregate averages to be informative. Yet in social and organizational settings, people routinely hide private doubts behind public compliance. When individual statements respond to perceived peer pressure while true beliefs remain unobservable, a group can project near-unanimous consensus even while a majority privately disagrees—making the system look stable right up until an abrupt shift exposes latent dissent.

To study these dynamics systematically, I have been developing an independent Python/Mesa agent-based modeling project (*Hidden Dissent, Visible Consensus*) organized around three complexity-science questions that bridge behavioral modeling and network structure:

1. **Private–Public Divergence:** How do reputational dissent costs, selective bounded-confidence attention, and noisy multi-hop information diffusion interact to sustain—or erode—a gap between private beliefs and public consensus when private states are strictly invisible to peers?
2. **Network Structure and Unequal Visibility:** Controlling for average degree across Erdős–Rényi, Watts–Strogatz, Barabási–Albert, and homophilic stochastic block graphs, when do clustering, segregation, and skewed influence weights protect pockets of dissent versus lock in false norms?
3. **Genuine Nonlinearity vs. Smooth Adjustment:** How can we distinguish true nonlinear bistability and hysteresis in public consensus collapses from steep but monostable linear responses to changing institutional costs or network rewiring?

My ongoing prototype focuses specifically on the **third question** using a synchronous, two-phase Mesa 3.5 model in which every agent maintains an unobservable private belief $b_i(t) \in [0, 1]$ and an observable public expression $e_i(t) \in [0, 1]$. Private beliefs update through a Friedkin–Johnsen anchored rule combining initial disposition, $\varepsilon$-filtered neighbor public expressions, and multi-hop signals diffusing via breadth-first search with hop-by-hop quality decay. Public expression solves a closed-form utility trade-off against a Hill-type norm-salience map $g_\gamma(m)$ with exponent $\gamma \ge 1$. I have also implemented a bounded log-odds belief alternative, automated `pytest` verification covering analytical limits and adversarial privacy invariance, and an interactive Solara dashboard that visibly separates observable network expressions from an observer-only private-belief diagnostic.

Multi-seed experiment scripts (`N = 80`, 20 seeds per condition), 2D parameter sensitivity grids, and controlled ablations let me separate nonlinear dynamics from functional-form artifacts: at $\gamma = 1$, high and low expression initializations relax toward a single equilibrium with near-zero hysteresis, whereas at $\gamma = 4$, opposing initial branches sustain wide hysteresis loops, elevated cross-seed susceptibility, and sharp cascade jumps when dissent costs drop or counter-evidence accumulates across neighborhoods. At the same time, the prototype remains deliberately stylized—its parameters are dimensionless rather than fitted to empirical survey data, and agents act myopically without strategic foresight, inverse inference about peers' self-censorship, or secondary sanctioning. The natural next step is testing which qualitative findings survive richer cognitive rules and exploring testable empirical proxies.

### Section 2: Working Within SFI's Interdisciplinary Community

Building this prototype independently has taught me both the power and the limits of working alone with Python and quantitative coursework. My Data Science and Business Analytics training helped me formalize update equations, build reproducible multi-seed pipelines, and write unit tests for edge cases, yet every modeling choice—from continuous $[0, 1]$ stances to myopic best responses—raised theoretical questions that sit outside standard analytics syllabi, spanning political economy, sociology, and statistical physics.

SFI's Undergraduate Complexity Research program offers the exact intellectual environment I cannot replicate on my own. Working on SFI's campus alongside researchers who routinely move between mathematical theory, agent-based computation, and empirical complex systems would let me pressure-test the assumptions behind my current work—for example, comparing myopic conformity against strategic signaling or connecting synthetic hysteresis diagnostics to observable empirical signatures—while discovering entirely new domains from fellow UCR students. Just as importantly, I understand that the summer is meant for fresh mentor-guided exploration rather than rigidly continuing a prior project; my Mesa prototype reflects how I think about complexity right now, and I would be excited either to deepen that line of inquiry or tackle a new cross-disciplinary problem alongside an SFI mentor. I hope to bring solid computational habits and curiosity while absorbing the deeper theoretical rigor of SFI's community.

---

## Brief Summary of Choices Made

### Structural and Framing Differences (Version A vs. Version B)

1. **Epistemic framing and tense:** Version A frames the entire model as a **proposed computational framework** ("I would like to explore," "I propose building"), matching an applicant pitching a clean summer idea before coding. Version B frames the exact same scientific questions as an **ongoing independent prototype** ("I have been developing," "My ongoing prototype addresses"), naming concrete implemented components (Mesa 3.5, `pytest` privacy invariance, multi-seed sweeps, Solara separation) while explicitly noting what the model does *not* establish empirically.
2. **Authenticity of undergraduate voice:** Both versions start from a concrete, relatable tension from second-year Data Science & Business Analytics (tabular averages and independent observations vs. coupled feedback and unobservable states), avoid grandiose phrases ("paradigm-shifting," "unprecedented," "revolutionize"), and treat SFI mentorship honestly—explicitly acknowledging that UCR summer projects are shaped collaboratively with mentors rather than locked in by the application statement.
3. **Methodological specificity:** In both versions, Section 1 states three distinct complexity-science questions (private–public divergence, topology/homophily/influence, and nonlinearity/shock thresholds) and focuses the detailed analytical/computational approach on **one** of them (Question 1 in Version A and Question 3 in Version B) so depth is not sacrificed to breadth.

### Word-Count Verification

Word counts below were computed directly on the body prose of each section (excluding markdown headings):

| Document Version | Section | Target Guideline | Actual Word Count | Status |
|---|---|---|---|---|
| **Version A (Proposed)** | Section 1 (Questions & Approach) | $\le 1$ page (~450–500 words) | 459 words | Within limit |
| **Version A (Proposed)** | Section 2 (SFI Community Fit) | $\le 0.5$ page (~200–250 words) | 227 words | Within limit |
| **Version B (Ongoing)** | Section 1 (Questions & Approach) | $\le 1$ page (~450–500 words) | 451 words | Within limit |
| **Version B (Ongoing)** | Section 2 (SFI Community Fit) | $\le 0.5$ page (~200–250 words) | 211 words | Within limit |
