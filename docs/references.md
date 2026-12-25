# References and Literature Attribution

This reference list documents the primary academic sources underlying *Hidden Dissent, Visible Consensus*, verifies every DOI or archival link, distinguishes established mechanisms from exploratory model adaptations, and records exact study details (sample, context, numerical results, and limitations) for every cited empirical finding.

---

## 1. Mechanism Provenance: Established Literature vs. Exploratory Adaptations

| Model Component | Provenance Classification | Primary Academic Basis | Exploratory Adaptation in This Model |
|---|---|---|---|
| **Private belief anchoring & weighted averaging** | Established mechanism | DeGroot (1974); Friedkin & Johnsen (1990, 1999) | Coupled to public expressions $e_j(t)$ rather than unobserved $b_j(t)$ |
| **Bounded-confidence selective attention ($\varepsilon$)** | Established mechanism | Deffuant et al. (2000); Hegselmann & Krause (2002) | Applied to $\lvert e_j(t) - b_i(t) \rvert \le \varepsilon$ to preserve belief privacy |
| **Weighted logit pooling (`weighted_logit_pooling`)** | Exploratory nonlinear pooling | Motivated by log-odds aggregation in Acemoglu et al. (2011) | Clipped weighted logit pooling without explicit prior/likelihood derivation (renamed from `bayesian_log_odds` for accuracy) |
| **Private vs. public separation & dissent cost ($c_i$)** | Established mechanism (binary/discrete in literature) | Asch (1951); Kuran (1989, 1991, 1995); Centola et al. (2005) | Continuous $[0,1]$ quadratic best-response formula $\frac{b_i + c_i g_\gamma}{1+c_i}$ |
| **Epistemic vs. normative influence split ($\alpha^{\text{ep}}, \alpha^{\text{norm}}$)** | Established psychological distinction | Deutsch & Gerard (1955) | Softmax / additive weighting over synthetic $(A_j, X_j, C_j, T_{ij}, R_{ij})$ |
| **Source credibility & interpersonal trust** | Established psychological/organizational constructs | Hovland et al. (1953); Mayer et al. (1995); Pornpitakpan (2004) | Synthetic Gaussian/copula attribute distributions and linear weight blend $\omega_T, \phi_X$ |
| **Nonlinear norm salience ($g_\gamma$ Hill vs. slope-matched logistic)** | Exploratory functional bridge | Qualitative threshold intuition from Granovetter (1978); Centola et al. (2005) | Smooth Hill and slope-matched logistic curves ($g'(0.5) = \gamma$); bistability depends on midpoint slope $\gamma$ |
| **Network topologies & weak-tie bridges** | Established network models & weak-tie theory | Watts & Strogatz (1998); Barabási & Albert (1999); Granovetter (1973); McPherson et al. (2001) | Exogenous two-block SBM $(1 \pm h)$ and $\theta_R$ tie-modulated forwarding |
| **Multi-hop BFS packet diffusion** | Exploratory network diffusion | Conceptual questions from Banerjee (1992); Bikhchandani et al. (1992); Acemoglu et al. (2011) | Deterministic best-weight relaxation BFS with decoupled accuracy, credibility, trust, and $\delta_{\text{hop}}$ |

---

## 2. Primary Theoretical and Computational References

1. **Acemoglu, D., Dahleh, M. A., Lobel, I., & Ozdaglar, A. (2011).** Bayesian learning in social networks. *The Review of Economic Studies*, 78(4), 1201–1236.  
   DOI: [10.1093/restud/rdr004](https://doi.org/10.1093/restud/rdr004)
2. **Asch, S. E. (1951).** Effects of group pressure upon the modification and distortion of judgment. In H. Guetzkow (Ed.), *Groups, Leadership and Men* (pp. 177–190). Carnegie Press. *(Classic laboratory demonstration of public conformity to an erroneous majority.)*
3. **Axelrod, R. (1997).** The dissemination of culture: A model with local convergence and global polarization. *Journal of Conflict Resolution*, 41(2), 203–226.  
   DOI: [10.1177/0022002797041002001](https://doi.org/10.1177/0022002797041002001)
4. **Banerjee, A. V. (1992).** A simple model of herd behavior. *The Quarterly Journal of Economics*, 107(3), 797–817.  
   DOI: [10.2307/2118364](https://doi.org/10.2307/2118364)
5. **Barabási, A.-L., & Albert, R. (1999).** Emergence of scaling in random networks. *Science*, 286(5439), 509–512.  
   DOI: [10.1126/science.286.5439.509](https://doi.org/10.1126/science.286.5439.509)
6. **Bikhchandani, S., Hirshleifer, D., & Welch, I. (1992).** A theory of fads, fashion, custom, and cultural change as informational cascades. *Journal of Political Economy*, 100(5), 992–1026.  
   DOI: [10.1086/261849](https://doi.org/10.1086/261849)
7. **Centola, D., Willer, R., & Macy, M. (2005).** The Emperor's Dilemma: A computational model of self-enforcing norms. *American Journal of Sociology*, 110(4), 1009–1040.  
   DOI: [10.1086/427321](https://doi.org/10.1086/427321)
8. **Deffuant, G., Neau, D., Amblard, F., & Weisbuch, G. (2000).** Mixing beliefs among interacting agents. *Advances in Complex Systems*, 3(1–4), 87–98.  
   DOI: [10.1142/S0219525900000078](https://doi.org/10.1142/S0219525900000078)
9. **DeGroot, M. H. (1974).** Reaching a consensus. *Journal of the American Statistical Association*, 69(345), 118–121.  
   DOI: [10.1080/01621459.1974.10480137](https://doi.org/10.1080/01621459.1974.10480137)
10. **Deutsch, M., & Gerard, H. B. (1955).** A study of normative and informational social influences upon individual judgment. *The Journal of Abnormal and Social Psychology*, 51(3), 629–636.  
    DOI: [10.1037/h0046408](https://doi.org/10.1037/h0046408)
11. **Friedkin, N. E., & Johnsen, E. C. (1990).** Social influence and opinions. *The Journal of Mathematical Sociology*, 15(3–4), 193–205.  
    DOI: [10.1080/0022250X.1990.9990069](https://doi.org/10.1080/0022250X.1990.9990069)
12. **Friedkin, N. E., & Johnsen, E. C. (1999).** Social influence networks and opinion change. *Advances in Group Processes*, 16, 1–29.
13. **Granovetter, M. S. (1973).** The strength of weak ties. *American Journal of Sociology*, 78(6), 1360–1380.  
    DOI: [10.1086/225469](https://doi.org/10.1086/225469)
14. **Granovetter, M. (1978).** Threshold models of collective behavior. *American Journal of Sociology*, 83(6), 1420–1443.  
    DOI: [10.1086/226707](https://doi.org/10.1086/226707)
15. **Hegselmann, R., & Krause, U. (2002).** Opinion dynamics and bounded confidence: Models, analysis and simulation. *Journal of Artificial Societies and Social Simulation (JASSS)*, 5(3), 2.  
    URL: [https://www.jasss.org/5/3/2.html](https://www.jasss.org/5/3/2.html)
16. **Hovland, C. I., Janis, I. L., & Kelley, H. H. (1953).** *Communication and Persuasion: Psychological Studies of Opinion Change*. Yale University Press.
17. **Kuran, T. (1989).** Sparks and prairie fires: A theory of unanticipated political revolution. *Public Choice*, 61(1), 41–74.  
    DOI: [10.1007/BF00116762](https://doi.org/10.1007/BF00116762)
18. **Kuran, T. (1991).** Now out of never: The element of surprise in the East European revolution of 1989. *World Politics*, 44(1), 7–48.  
    DOI: [10.2307/2010422](https://doi.org/10.2307/2010422)
19. **Kuran, T. (1995).** *Private Truths, Public Lies: The Social Consequences of Preference Falsification*. Harvard University Press.
20. **Mayer, R. C., Davis, J. H., & Schoorman, F. D. (1995).** An integrative model of organizational trust. *Academy of Management Review*, 20(3), 709–734.  
    DOI: [10.5465/amr.1995.9508080335](https://doi.org/10.5465/amr.1995.9508080335)
21. **McPherson, M., Smith-Lovin, L., & Cook, J. M. (2001).** Birds of a feather: Homophily in social networks. *Annual Review of Sociology*, 27, 415–444.  
    DOI: [10.1146/annurev.soc.27.1.415](https://doi.org/10.1146/annurev.soc.27.1.415)
22. **Pornpitakpan, C. (2004).** The persuasiveness of source credibility: A critical review of five decades' evidence. *Journal of Applied Social Psychology*, 34(2), 243–281.  
    DOI: [10.1111/j.1559-1816.2004.tb02547.x](https://doi.org/10.1111/j.1559-1816.2004.tb02547.x)
23. **Watts, D. J., & Strogatz, S. H. (1998).** Collective dynamics of 'small-world' networks. *Nature*, 393(6684), 440–442.  
    DOI: [10.1038/30918](https://doi.org/10.1038/30918)

---

## 3. Empirical Benchmark Studies (With Exact Context, Sample, Numerical Results, and Limitations)

These studies provide qualitative external benchmarks discussed in `docs/empirical_relevance.md`. None are used to fit parameters in `SimulationConfig`.

1. **Bond, R., & Smith, P. B. (1996).** Culture and conformity: A meta-analysis of studies using Asch's (1952b, 1956) line judgment task. *Psychological Bulletin*, 119(1), 111–137.  
   - **DOI:** [10.1037/0033-2909.119.1.111](https://doi.org/10.1037/0033-2909.119.1.111)  
   - **Sample / Context:** Meta-analysis of **133 studies** across **17 countries** using Asch-style visual line-judgment conformity tasks with experimental confederate majorities.  
   - **Reported Numerical Result:** Pooled conformity effect sizes of **weighted mean $d = 0.92$** (95% CI $[0.89, 0.96]$), unweighted mean $d = 1.06$, median $d = 0.96$; majority size showed diminishing marginal increases past ~3 confederates, and collectivist samples exhibited significantly higher conformity than individualist samples.  
   - **Limitations:** Laboratory perceptual tasks with unambiguous stimuli and artificial confederate unanimity do not measure sustained multi-round social networks or political/organizational preference falsification.

2. **Prentice, D. A., & Miller, D. T. (1993).** Pluralistic ignorance and alcohol use on campus: Some consequences of misperceiving the social norm. *Journal of Personality and Social Psychology*, 64(2), 243–256.  
   - **DOI:** [10.1037/0022-3514.64.2.243](https://doi.org/10.1037/0022-3514.64.2.243)  
   - **Sample / Context:** Four studies of undergraduate students at **Princeton University** (Study 1 $N = 132$; Study 2 $N = 242$) rating personal comfort vs. perceived "average student" comfort with campus alcohol practices on an 11-point scale ($1$–$11$), plus longitudinal tracking across a semester.  
   - **Reported Result:** Students consistently rated their own comfort significantly lower than what they estimated for the average student and peers, while underestimating dispersion in peer attitudes; longitudinally (Study 3), male students shifted personal attitudes/drinking toward the misperceived norm over the semester whereas female students did not.  
   - **Limitations:** Single elite U.S. campus domain; measures perceived norms and self-reported comfort rather than directed trust graphs or explicit public-speaking sanctions.

3. **Becker, J., Brackbill, D., & Centola, D. (2017).** Network dynamics of social influence in the wisdom of crowds. *Proceedings of the National Academy of Sciences (PNAS)*, 114(26), E5070–E5076.  
   - **DOI:** [10.1073/pnas.1615978114](https://doi.org/10.1073/pnas.1615978114)  
   - **Sample / Context:** **$N = 1,360$** online participants completing quantitative estimation tasks across three randomized conditions: decentralized peer networks, centralized hub-dominated networks, and independent controls.  
   - **Reported Numerical Result:** Decentralized network interaction produced an average **10% reduction in group-mean error**, whereas centralized networks were volatile and could amplify error depending on the central node's accuracy.  
   - **Limitations:** Short-horizon factual estimation tasks without reputational dissent costs or interpersonal trust asymmetry.

4. **Moussaïd, M., Kämmer, J. E., Analytis, P. P., & Neth, H. (2013).** Social influence and the collective dynamics of opinion formation. *PLOS ONE*, 8(11), e78433.  
   - **DOI:** [10.1371/journal.pone.0078433](https://doi.org/10.1371/journal.pone.0078433)  
   - **Sample / Context:** **$N = 59$** experimental participants answering 15 factual estimation items with confidence ratings ($1$–$6$) before and after observing peer estimates and confidence levels.  
   - **Reported Result:** Opinion revision depended systematically on opinion discrepancy and relative confidence; process simulations derived from the empirical rule exhibited competing "expert" (confident minority) and "majority" attractors.  
   - **Limitations:** Small laboratory sample on numerical trivia without long-term social ties, identity stakes, or private-vs-public divergence.
