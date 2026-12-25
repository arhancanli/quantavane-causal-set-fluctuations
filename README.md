# Fluctuations of the causal set d'Alembertian and action in regions with caustics

**Arhan Canli** (Quantavane). Preprint, version 3.0, 25 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed, and not checked by anybody outside the project. The proofs are not formalized in a proof assistant.

In causal set theory spacetime is a discrete partial order. The d'Alembertian and the action of Benincasa and Dowker (2010) are random numbers: they change from one random sprinkling of points to the next. This paper asks how far a single sprinkling is from the mean in four-dimensional regions in which light has been focused, and whether the known divergence of the mean at light-cone cusps can be seen on a single sprinkling.

## Known before
- **The operator in flat space.** The size of the fluctuations is due to R. Sorkin ([gr-qc/0703099](https://arxiv.org/abs/gr-qc/0703099)). The leading coefficient: Z. He (10 December 2026, DOI 10.5281/zenodo.25030467, since removed from Zenodo; we know only the description) and S. Agnese ([zenodo.25461919](https://doi.org/10.5281/zenodo.25461919), 20 December 2026). Earlier parts: S. Kaneko, A. M. Khedayr. A decomposition of such variances: Moradi, Yazdi and Zilhão ([arXiv:2407.03395](https://arxiv.org/abs/2407.03395)).
- **The action.** C. Echeverría-Arrondo ([repository](https://github.com/carlosecheverriaarrondo/Conjuntos_causales), [zenodo.23413235](https://doi.org/10.5281/zenodo.23413235), October 2026) has, for the action without smearing in flat and cosmological regions, a calculation of one term and simulations that lead to the exponent 1/2 of the variance (in our normalisation); this was missing in versions 1.0 and 1.1. S. Yan ([zenodo.25523945](https://doi.org/10.5281/zenodo.25523945), 22 December 2026) has the lower bound of our Theorem 2 for flat causal intervals, two cosmological light cones and small normal causal intervals, the logarithm of the second-order term in flat space with its constant, the exact mean effect of one added point in a flat causal interval (Appendix C; one half of our proof of this formula is Yan's), and a normal approximation from which our Theorem 3 follows for flat causal intervals. For flat causal intervals the bound, with the logarithm, is also contained in a record of Z. He (10 December 2026, DOI 10.5281/zenodo.25034521, since removed from Zenodo; we know only the description). That description also states an upper bound for flat causal intervals, and the leading term for the action without smearing.
- **Means in curved spacetime.** The operator and the action are due to D. M. T. Benincasa and F. Dowker ([arXiv:1001.2725](https://arxiv.org/abs/1001.2725)). The limit of the operator in curved spacetime near a point: A. Belenchia, D. M. T. Benincasa and F. Dowker ([arXiv:1510.04656](https://arxiv.org/abs/1510.04656)). The mean action of small curved causal intervals to leading order in the curvature, with the term of the joint: L. Machet and J. Wang ([arXiv:2007.13192](https://arxiv.org/abs/2007.13192)).
- **The divergence of the mean** with the exponent 3/14: the public repository [q5m-ai/causal-sets](https://github.com/q5m-ai/causal-sets), [pull request 164](https://github.com/q5m-ai/causal-sets/pull/164) (October 2026), for one explicit slab. General causal intervals: [causal-set-action-at-cusps](https://github.com/arhancanli/quantavane-causal-set-action-at-cusps). The operator: [causal-set-stability-at-cusps](https://github.com/arhancanli/quantavane-causal-set-stability-at-cusps).

## Results
ρ is the density of the sprinkling, σ ≤ ρ the density that belongs to the smearing length (σ = ρ: no smearing). Dimension four, kernels with finitely many layers, any compact causally convex region of a globally hyperbolic spacetime, unless a result says otherwise.

1. **Operator.** The variance at a point has the exact order σ^(5/2)/ρ, through all caustics, as in flat space, if the field does not vanish on the past light cone of the point.
2. **Action, any region.** The variance lies between multiples of σ^(5/2)/ρ² and σ²/ρ.
3. **One sprinkling without smearing.** If the joint of the region has a regular point, the action does not concentrate on the scale ρ^(1/4) around any number.
4. **At cusps.** The mean of the action moves only by ρ^(3/14). So for ρ → ∞ no comparison of the unsmeared action of one sprinkling with a threshold detects the divergence of the mean. After smearing with σ^(11/7) ≪ ρ it is visible; result 9 improves this. For the operator the condition σ^(29/14) ≪ ρ is necessary and sufficient, for convergence in mean square and in probability.

5. **Action, flat causal interval of volume 1, four layers** (since 2.0). The first-order term of the variance is (σ^(1/2)/ρ)(2.5576 log σ + O(1)), and the whole variance is this plus (σ^(5/2)/ρ²)(0.5309 log σ + O(1)). The second term is due to He and Yan; its constant and proof are Yan's.
6. **Action, small regions** between points or spacelike hypersurfaces in any spacetime, and such regions of any size in flat space (since 2.0), for kernels f with ∫ s^(−1/2) f(s) ds = 0, as the one with four layers. The variance is at most a multiple of σ(1+log σ)²/ρ + σ^(5/2)(1+log σ)/ρ². So the order σ^(5/2)/ρ² of the lower bound is right up to one logarithm if σ^(3/2) ≥ ρ(1+log σ), in particular without smearing.
7. **Action, regions of any size** between points or spacelike Cauchy hypersurfaces, for the same kernels (new in 3.0). Suppose that two points of the region that are joined by null geodesics, but by no timelike curve, are never conjugate. Then the variance is at most a multiple of σ^(5/4)/ρ + σ^(5/2)(1+log σ)/ρ². So the order of the lower bound is right up to one logarithm if σ ≥ ρ^(4/5), in particular without smearing. Light cones may cross themselves, and there is no condition on curvature, joints, corners or tips. Folds of light cones never lie on such pairs, as was shown in [causal-set-continuum-limit](https://github.com/arhancanli/quantavane-causal-set-continuum-limit); so folds alone cost nothing.
8. **Higher-order terms with cusps** (new in 3.0). They stay of the order σ^(5/2)(1+log σ)/ρ² if the only conjugate pairs of this kind are simple cusps.
9. **Cusps** (new in 3.0). For regions in general position the bound of result 7 holds with simple cusps too. For kernels with the right limit in flat space and a non-zero cusp coefficient, the cusp term of the mean, of size σ^(3/14), is visible in mean square if σ^(29/14) log σ ≪ ρ², and only if σ^(29/14) ≪ ρ². In lengths: a smearing length ℓ_k ≫ ℓ^(28/29) L^(1/29), up to a logarithm, only a little longer than the discreteness length ℓ. The average over n sprinklings without smearing shows it if n ≫ ρ^(1/14) log ρ, and not if n stays below a multiple of ρ^(1/14).

The numbers are those of the theorems in the paper. Results 1 to 6 have not changed.

## What it does not say
- The law of the fluctuations in regions with caustics is not determined, and nothing is said about the sign of the action of a single sprinkling.
- Whether the logarithm is there in curved regions is open. The true order of the first-order term is open too. This term is σ/ρ times the integral of h², where h is the mean effect of one added point. At simple cusps, under the conditions of the second half of result 9, this integral is known to lie between multiples of σ^(−4/7) and σ^(1/4) for large σ.
- Foci stronger than simple cusps are not covered by results 7 to 9, for example the closed static universe R × S³ for longer than π (radius 1). For the variance of the action there, only the two bounds of result 2 are known.
- At cusps, below the threshold of result 9, we show only that convergence in mean square fails for the smeared action, not that the cusp term is hidden there.
- "Not detected" is meant for tests that compare the value of the unsmeared action with a threshold. Other functions of the same causal set can see the term; the smeared action does.
- The region is fixed while the density grows. Regions without a regular joint point are not covered by result 3. Nothing is said about a sum over causal sets.
- Results 1 to 3 and 5 to 7 use a few statements on the volume of causal intervals from the preprint [causal-set-continuum-limit](https://github.com/arhancanli/quantavane-causal-set-continuum-limit). Results 4, 8 and 9 use two more preprints, and in results 4 and 9 the sign of one constant is computer-assisted. No program tests results 7 to 9. The second term of result 5 uses Theorem 4.3 of Yan. None of these preprints is peer reviewed.
- Our simulations in flat space do not show the exponent 1/2 of the variance of the unsmeared action. The local exponent falls from 0.99 ± 0.02 to 0.57 ± 0.11 between ρ = 200 and ρ = 6400. The larger runs of Echeverría-Arrondo are compatible with 1/2.

## What a reader should check
Section 2, Lemma 1 (iii) and (iv): the geometry near one point that replaces all normal forms at caustics. Section 5 (fourth moments) can be read alone after Lemma 1. In Section 6: Lemmas 4 to 6, and step (i) of "Many pairs of balls". In Section 8: Lemma 8 and the cancellation under the reflection v → −v in "The double integral". In Section 9: Lemma 10 (positivity along a null geodesic without conjugate points), Lemma 11 (near the boundary only the square mean over z counts), and formula (38), which is exactly odd in v′. In Section 10: Lemma 17 (scaled variables near a cusp, in a frame that is orthogonal in the form Q) and the list in "The surfaces near a cusp".

## Programs
Python 3.12: `pip install numpy==2.5.4 scipy==1.18.1` (scipy only for `first_term.py`). Each test ends with a line that begins with `RESULT` and returns the exit code 1 if it fails. No theorem depends on these programs.

| Program | What it does | Control, must give the opposite answer |
|---|---|---|
| `exact.py` | exponents, units, flat identities, in rational arithmetic | `exact.py wrong`: changed exponents and one wrong sign |
| `first_term.py` | the exact formula behind result 5, in rational arithmetic and against sampling, and the logarithm of the first-order term | `first_term.py control`: one row of the formula with a wrong sign |
| `interior.py` | the mean effect of one added point in the middle of a closed universe, R × RP³ and R × S³, against an expansion by hand (last table of the paper) | `interior.py control`: layer coefficient −9.01 instead of −9 |
| `scatter.py` | simulation in flat space, tested against exact means; `run SEED RHO SAMPLES` gives the table of the paper | `scatter.py control`: layer coefficient −6 instead of −8 |
| `mc.py` | second simulation with another way to count, also behind a thin lens; `check` tests the lens code with the lens off | `mc.py control`: the same test with the lens on |

The numbers of the paper (some minutes each): `scatter.py run 11 200 20000 800 6000`, `scatter.py run 12 3200 2000`, `scatter.py run 13 6400 300`; `mc.py flat 800 1500 31`, `mc.py flat 3200 150 34`, `mc.py lens 200 600 32`, `mc.py lens 800 150 33`.

`run_and_check.sh` runs a program and requires the expected RESULT line in its output. The workflow `Checks` runs the short tests, the workflow `Paper` compiles the text.

## Use of AI
Artificial intelligence was used for assistance: in finding and writing the proofs, in the programs, in the literature search, in the internal checks and in the text. The author takes responsibility for the content.

## Licence
Copyright (c) 2026 Arhan Canli (Quantavane). Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).

If you know earlier work, please open an issue and it will be credited.
