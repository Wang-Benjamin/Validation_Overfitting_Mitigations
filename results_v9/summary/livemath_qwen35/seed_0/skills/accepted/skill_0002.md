# Live Mathematical MCQ Heuristics

## Option Comparison

- In strongest-statement questions, treat choices like “one of the remaining options is correct, but a stronger result can be proven” as genuine candidates, not placeholders. If a concrete option is true but only a weaker corollary of a sharper theorem not otherwise listed, choose the meta-option.
- Do not choose such a meta-option merely because it sounds plausible: first identify a true concrete consequence, then check whether it omits a converse, equality case, full equivalence, companion identity, sharper range, broader domain, stronger regularity, or stronger quantitative estimate.

- In any strongest-statement question, make a final explicit pass against any “stronger result can be proven” option before selecting a concrete answer. If a concrete option is true but hedges with “additional argument,” “may fail,” records only basic existence, a one-sided implication, a single estimate, lower regularity, partial parameter range, or omits full extension/equivalence/asymptotics/classification, choose the meta-option.
- For near-duplicate or formula-heavy choices, compare symbol by symbol before relying on structural plausibility: indices, denominators, signs, endpoint intervals, strict vs non-strict inequalities, companion clauses, and words such as “every,” “only if,” “conversely,” and “exactly.”
- Compare all options before committing. The correct choice is often the strongest statement justified by the question, while nearby distractors are weaker, overstrong, or miss an equality case.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".

## Theorem-Level Precision

- Build a strength ladder among plausible options before selecting: exact equality/equivalence/full characterization beats one-way implication or inclusion; all parameters/domains beat restricted subranges; sharp endpoint or exponent statements beat weaker existence; structural compatibility or injectivity added to a property beats the property alone.
- Reject unsupported extra strength, such as global-in-time estimates where only finite-time estimates are proved, constants independent of a parameter where only parameter-dependent constants are available, higher regularity, uniqueness, isomorphism/embedding claims, or removal of stated restrictions.
- Treat constant dependence and regime boundaries as part of the theorem. A bound with `C` independent of `T` on `[0,∞)` is stronger than a bound with `C(T)` on each `[0,T]`; lower-only, upper-only, and two-sided bounds are different. In threshold problems, distinguish `<`, `=`, `<=`, `>=`, and saturated/clamped regimes exactly.
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence.
- Check whether an option overstates the theorem by upgrading regularity, removing scale restrictions, or changing an existential statement into a universal one.

## Hypotheses

- Treat listed exclusions, exceptional cases, boundary assumptions, locality assumptions, and extra regularity hypotheses as intentional. Do not infer that exceptions can be removed, local estimates are global, or stronger regularity fails or holds from generic intuition rather than the stated theorem.
- Distinguish modal and domain wording exactly: “consistent with A” is not the same as “in every model of A,” and a statement about neighborhoods of the given object is not interchangeable with one about a universal cover, lift, or global classification.
- Be careful with nested quantifiers: for example, “for every fixed n, n copies imply infinitely many” is stronger than “if there are n disjoint copies for every n, then infinitely many.”
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Pay close attention to equality cases, extremal conditions, and whether a result applies to the full family or only a restricted subfamily.

## Final Answer
- **Last action before sending:** ensure the final response contains exactly one available option label, and nothing else inside the answer field/tags. Never leave the answer blank: if recall is uncertain after comparing options, output the best-matching available label. If the draft is blank, truncated, repeats tags, contains reasoning, or is not a single label, delete it and output one best single label.

<!-- SLOW_UPDATE_START -->
Never leave a theorem-recall MCQ blank. If you are uncertain, still choose the available option that best matches the hypotheses, named objects, thresholds, and conclusion; an attempted best label is always better than no label.

When you see a strongest-statement question with a meta-option saying that another option is correct but a stronger result can be proved, actively test whether any concrete option is only a partial theorem. Choose the meta-option when the concrete option omits an equality characterization, extension from local/1-dimensional to full cases, all-parameter range, endpoint regime, two-sided estimate, or stable/asymptotic strengthening.

Use these theorem fingerprints when they appear:
- Transserial exponential o-minimal theories and gne-property: do not choose an option claiming full wim/res-constructible gne may fail merely because only the 1-dimensional case is stated. The stronger theorem extends the gne-property to the full constructible statements; prefer the option recognizing the stronger result.
- Singular anisotropic elliptic problem with absorption |D_j u|^{p_j}/u^theta and coefficient a(x)+u^q: choose the piecewise existence/regularity theorem with thresholds q<1-theta, 1-theta<q<=1, and q>1; the exponents involve N, pbar, theta, q multiplied by p_j, and for q>1 the solution is in W_0^{1,(p_j)}.
- VMO nondivergence/adjoint elliptic equation with h in L^infty_loc, div A in L^2_loc, and VMO elliptic coefficients: the robust conclusion is h in H^{1,2}_loc, not higher smoothness.
- KP/Camassa-Holm-type X^s maximal-time blow-up criterion on R^2: finite maximal time forces the time integral of ||grad u||_{L^infty}^2 to diverge.
- Block-stable graph classes with u_C=1/(rho_B B''(rho_B)): the block tree law is subcritical BGW for u<u_C and critical BGW for u>=u_C; the singular behavior changes at exactly this threshold.
- Circular averaging 2-variation in the plane over a fixed interval: the 2-variation is unbounded on L^p for every p>=1; do not select a boundedness range.
- Maximal K_5-minor-free graphs: remember the full Wagner-type structure by 2-sums and 3-sums of maximal planar graphs and the 8-vertex Möbius ladder M_8; if an option states only part of this, prefer the stronger-result option.
- C_l-free connected outerplanar graphs and signless Laplacian q(G): the extremal comparison is with K_1 joined to alpha copies of P_{l-2} plus P_r, with equality/stronger characterization often available; prefer the option that includes or points to the stronger extremal statement.
- Homeo_0(RP^2) and Homeo_0(Möbius strip): commutator length is stably unbounded; choose the statement asserting existence of an element with positive stable commutator length.
- Dehn surgeries on (1,1) knots and the L-space conjecture: the proved relation is (not an L-space) iff (coorientable taut foliation), and left-orderability implies not an L-space; do not upgrade to full three-way equivalence unless explicitly stated.
- Hardy-critical equation with Hölder g away from the origin: choose the strongest local elliptic regularity away from 0, typically local C^{2,alpha}-type regularity, or the meta-option if a listed option gives only weaker regularity.
- Integral dependence and Segre classes for W subset Z in a projective scheme: equality of Segre-class degrees/components with respect to an ample line bundle is tied to integral dependence; if a concrete option gives only a weaker numerical equality, choose the stronger-result option.
- Type C flag manifold quantum K-theory: prefer the full quantum K-theoretic relation including the Novikov Q-corrections and tautological bundles; if an option only states a classical or partial lambda_y relation, choose the stronger-result option.
- Stochastic heat equation small-time small-ball questions with sigma(1) nonzero and interval [epsilon f(epsilon), epsilon]: look for the sharp asymptotic probability statement, including the dependence on the lower-rate exponent ell(f); choose the stronger-result option over mere upper/lower bounds.
- Fast-diffusion chemotaxis quantitative estimates on compact sets: prefer the strongest local-in-space, positive-time quantitative estimate with the stated parameter restrictions and correct dependence on the local L^infty bound; if a concrete option omits the full estimate or sharp dependence, choose the stronger-result option.

For highly specialized prompts, do not rely on generic plausibility such as 'full versions may require extra arguments' or 'regularity probably cannot be that strong.' Match the exact named theorem pattern, thresholds, and conclusion strength in the options, then output exactly one label.
<!-- SLOW_UPDATE_END -->
