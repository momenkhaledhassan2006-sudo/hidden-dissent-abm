# Empirical Relevance, Candidate Datasets, and Qualitative Benchmarks

*Hidden Dissent, Visible Consensus* is a **stylized theoretical agent-based model**. Its numerical parameters and individual/dyadic attributes ($A_i, X_i, T_{ij}, R_{ij}, \chi_i$) are synthetic. This document evaluates whether publicly accessible datasets can directly calibrate or validate the model, specifies the exact measurements required for a future empirical test, and connects the model qualitatively to published empirical studies without claiming empirical validation.

---

## 1. Evaluation of Candidate Public Datasets

To directly calibrate or validate the core mechanisms of this model, a dataset would need **jointly** measured: (1) individual attitudes/opinions over multiple waves, (2) a distinction between private attitudes and publicly expressed stances, (3) genuine sociocentric (whole-network) ties, (4) directed interpersonal trust distinct from mere contact frequency, (5) age and topic-specific expertise, and (6) information exposure.

The table below evaluates six prominent public datasets against all seven criteria from Part 9 of the project specification.

| Dataset | (1) Information Contained | (2) Genuine Network Relationships? | (3) Trust vs. Mere Contact? | (4) Repeated Opinion Measures? | (5) Age & Expertise Available? | (6) Accessibility & Licensing | (7) Can It Calibrate/Validate This Model? |
|---|---|---|---|---|---|---|---|
| **Add Health** (National Longitudinal Study of Adolescent to Adult Health) | School-based longitudinal adolescent-to-adult surveys on health, social behaviors, demographics, and peer nominations (Waves I–VI). | **Restricted-use only:** Full sociocentric school friend rosters require a Restricted-Use Data Contract. Public-use files (~1/3 subsample) strip alter IDs and provide only ego summary variables. | Friendship nominations & interaction frequency; lacks directed topic-specific interpersonal trust $T_{ij}$ separate from friendship $R_{ij}$. | Health behaviors and some attitudes across multi-year waves, though not high-frequency opinion-vs-expression panels. | Age/grade available; lacks topic-specific domain expertise $X_j$. | Public-use via UNC Dataverse / ICPSR with DUA; full networks restricted. | **No.** Public-use lacks network edges; even restricted files lack directed $T_{ij}$ vs. $R_{ij}$ and private-vs-public stance divergence. |
| **General Social Survey (GSS)** (NORC, including 2004 Network Module) | Nationally representative U.S. adult attitudes, demographics, generalized trust (`trust`, `fair`, `helpful`), and 2004 "important matters" name generator. | **Egocentric only:** Captures respondent-reported ego-alter lists, not closed sociocentric group graphs needed for multi-hop BFS diffusion. | Measures generalized social/institutional trust, not directed edge-level trust $T_{ij}$ across a mapped community. | Repeated cross-sections primarily (some short rotating panels); lacks rapid opinion-expression tracking. | Age and educational attainment available; topic-specific expertise varies by module. | Freely downloadable via NORC GSS Data Explorer / ICPSR. | **No.** Egocentric snapshots lack closed network topology, directed dyadic trust, and private-vs-public measurement separation. |
| **MIT Social Evolution** (Madan, Chronis & Pentland, 2008–2009) | Mobile phone Bluetooth proximity, call/SMS logs, WLAN, and periodic experience-sampling surveys for ~80+ undergraduates in one MIT dormitory. | **Yes (proximity/comm):** Continuous co-location and communication graphs within a bounded dorm community. | Measures contact/proximity frequency and self-reported closeness, not directed epistemic trust $T_{ij}$ vs. closeness $R_{ij}$. | Periodic surveys on political opinions and health/lifestyle items across the academic year. | Undergraduate cohort (narrow age range); lacks topic-specific expertise measures. | Academic/research release via MIT Reality Commons (subject to data request/terms). | **No.** Closest in small-community scale ($N \approx 80$), but narrow age variance, no topic expertise, and no private-vs-public falsification instrument. |
| **NetSense / NetHealth** (Univ. of Notre Dame, Striegel et al., 2011–2019) | Multi-year longitudinal smartphone communication metadata (calls, texts), psychometric surveys, and social network waves among incoming college cohorts. | **Yes:** Communication graphs and surveyed peer networks across multiple semesters. | Tracks communication frequency and social closeness; lacks separate directed epistemic trust ratings per alter. | Multi-semester attitude, value, and well-being surveys. | College cohort (minimal age variation); academic major/background only as rough proxy. | Controlled academic access via Notre Dame Center for Network Science and Data. | **No.** Restricted to narrow undergraduate age cohorts without private-vs-public preference falsification or directed epistemic trust. |
| **Swiss StudentLife** (ETH Zurich Social Networks Lab, 2016–2020) | Multi-cohort longitudinal study ($N > 1,100$ across 3 cohorts) mapping friendship, study, and support networks alongside digital traces and mental-health/attitude surveys. | **Yes (multiplex):** Explicit directed friendship, study-partner, and support nominations across multiple waves. | Separates *study/advice* ties from *friendship* ties (a valuable proxy for epistemic vs. normative ties), though not explicit continuous trust $T_{ij}$. | Repeated multi-wave surveys across 3-year undergraduate programs. | Narrow young-adult cohort; academic background rather than general topic expertise. | Restricted research access / summary metadata through ETH Social Networks Lab. | **Partially informative conceptually, but No for calibration.** Multiplex study-vs-friendship distinction mirrors $\alpha^{\text{ep}}$ vs. $\alpha^{\text{norm}}$, yet narrow age range and absence of private-vs-public elicitation prevent calibration. |
| **ANES & ESS** (American National Election Studies; European Social Survey) | Large national probability samples of political attitudes, media/info exposure, demographics, and generalized/institutional trust (plus some ANES ego discussion batteries). | **No (egocentric at best):** No closed sociocentric community graphs. | Generalized and institutional trust items (e.g., ESS 3-item Social Trust Scale); not dyadic $T_{ij}$ over network edges. | ANES includes multi-wave election panels; ESS is primarily repeated cross-section (with newer online probability panels). | Wide adult age distribution and education; lacks domain-specific expertise per network alter. | Publicly available upon registration via ANES and ESS / GESIS portals. | **No.** Strong on nationally representative age/attitude/generalized-trust benchmarks, but lacks whole-network structure and dyadic relational data. |

### Honest Conclusion on Dataset Availability

No publicly accessible dataset currently satisfies all requirements needed to empirically calibrate or validate this model. Existing datasets divide into two incomplete classes:
- **Large probability surveys** (GSS, ANES, ESS) measure broad age ranges, attitudes, and generalized trust, but lack closed network topologies and dyadic trust/closeness matrices.
- **Bounded campus network studies** (MIT Social Evolution, NetSense, Swiss StudentLife) capture genuine sociocentric graphs over time, but sample narrow young-adult age cohorts and do not separately measure private vs. publicly expressed stances under social sanctions.

Forcing an empirical fit onto mismatched data (for example, fitting `dissent_cost` or $\beta_T$ to egocentric survey cross-sections) would manufacture false validation. The model therefore remains explicitly **theoretical**.

---

## 2. Measurements Required to Test This Model Empirically

Testing the model's micro-level equations and macro predictions on human participants would require a dedicated longitudinal network or online-experiment design collecting:

1. **Separated private and public stances ($b_i(t)$ vs. $e_i(t)$):**  
   Repeated measurements on the same topic using (a) an anonymous, unattributed private elicitation (or list/randomized-response design for sensitive norms) paired with (b) an attributed, peer-visible public statement or vote.
2. **Directed dyadic trust ($T_{ij}$) vs. tie strength ($R_{ij}$):**  
   Pairwise ratings within a bounded group ($N \approx 40$–$150$) distinguishing *"How much do you rely on person $j$'s judgment on this topic?"* ($T_{ij}$) from *"How close or socially connected are you to person $j$?"* ($R_{ij}$).
3. **Independent age ($A_j$) and topic-specific expertise ($X_j$):**  
   Measured in a setting where age and domain competence are not perfectly collinear (e.g., workplace teams, civic panels, or controlled lab groups with measured task expertise).
4. **Controlled information exposure and exogenous sanction shifts:**  
   Timestamped factual signals seeded to known nodes, combined with an observed or randomized reduction in attribution/social cost (analogous to `shock_type="dissent_cost"`).

---

## 3. Qualitative Benchmarks from Published Empirical Research

Although full parameter calibration is not possible with existing public datasets, four published empirical studies provide relevant **qualitative benchmarks** against which the model's behavior can be checked—noting carefully each study's sample, task, and limitations.

1. **Normative conformity under unanimity (Bond & Smith, 1996, DOI: [10.1037/0033-2909.119.1.111](https://doi.org/10.1037/0033-2909.119.1.111)):**  
   In a meta-analysis of **133 Asch-paradigm studies across 17 countries**, Bond and Smith reported large public conformity effects (**weighted mean $d = 0.92$**, 95% CI $[0.89, 0.96]$; unweighted $d = 1.06$, median $d = 0.96$), increasing sharply up to ~3 unanimous confederates before leveling off, with higher conformity in collectivist than individualist cultures.  
   *Qualitative model link:* Matches the core assumption that unanimous perceived peer expression shifts public compliance ($e_i$) away from private judgment ($b_i$) and motivates nonlinear majority saturation ($g_\gamma$), though laboratory line-judgment trials cannot calibrate continuous multi-round $\gamma$ or $c$.

2. **Pluralistic ignorance and self–other discrepancy (Prentice & Miller, 1993, DOI: [10.1037/0022-3514.64.2.243](https://doi.org/10.1037/0022-3514.64.2.243)):**  
   Across four studies of **Princeton University undergraduates** (Study 1 $N=132$, Study 2 $N=242$; 11-point comfort scales $1$–$11$), students privately reported significantly lower comfort with campus drinking norms than they attributed to the average student, while underestimating dispersion in peer attitudes. Over a semester (Study 3), male students shifted personal attitudes toward the misperceived norm while female students resisted private assimilation.  
   *Qualitative model link:* Directly parallels Family B (`combined` / `conformity_dissent`) where agents perceive high uniform public endorsement ($\bar{e}_T \approx 0.78$–$0.84$, `public_expression_concentration` $\approx 0.99$) while privately dissenting ($\bar{b}_T \approx 0.23$–$0.35$), and shows that private assimilation vs. resistance can vary across subgroups ($\lambda_{\text{soc}}$ / $\chi_i$).

3. **Network centralization vs. decentralized learning (Becker, Brackbill & Centola, 2017, DOI: [10.1073/pnas.1615978114](https://doi.org/10.1073/pnas.1615978114)):**  
   In an online experiment with **$N = 1,360$ participants** solving numerical estimation tasks, decentralized peer networks reduced mean estimation error by an average of **10%**, whereas centralized star-like networks were volatile and could amplify collective error when the central hub was biased.  
   *Qualitative model link:* Aligns with Experiment 1 (`fixed` node-0 vs. `random` seeding) and Experiment 4: decentralized information access (`info_only`) moves populations smoothly toward $v_{\text{true}}$, whereas concentrating influence or bottlenecks around single nodes makes group accuracy sensitive to who holds visibility and trust.

4. **Expert vs. majority attractors in opinion formation (Moussaïd, Kämmer, Analytis & Neth, 2013, DOI: [10.1371/journal.pone.0078433](https://doi.org/10.1371/journal.pone.0078433)):**  
   In an empirical estimation experiment (**$N = 59$ subjects**, 15 factual items, 1–6 confidence scales), peer revision depended on opinion discrepancy and relative confidence, generating two competing attractors in group simulations: a confident minority ("expert effect") and a large lay consensus ("majority effect").  
   *Qualitative model link:* Resonates with the competition between bounded-confidence / expertise-weighted private updating ($\varepsilon, X_j$) and majority norm salience ($g_\gamma(\bar{e}^{\text{norm}})$), though Moussaïd et al. studied factual estimates without reputational penalties ($c_i$) or long-term social ties.
