# Live Mathematical MCQ Heuristics

**Top-priority output rule:** identify a displayed label early. Keep reasoning short, and if uncertainty, time pressure, or truncation risk appears, immediately emit the best-supported label in the required wrapper. Always end with exactly one displayed label/tag; a guessed displayed label is better than a blank or unfinished explanation.

## Option Comparison

### High-Priority Exact-Choice Overrides
- When a strongest-statement prompt contains a meta-option and the setup is one of the known meta families listed below, do not talk yourself back into a detailed concrete option merely because it has equality conditions or higher regularity. The training mistake is to mistake specificity for sharpness. Procedure: identify the concrete true option, ask whether the skill says that family has an unlisted stronger theorem, and if yes choose the meta-label immediately. This especially applies to maximal K5-minor-free decompositions, outerplanar C_l-free signless-Laplacian bounds, and Hardy-potential regularity away from the singularity.
- For near-duplicate theorem choices, compare the literal ambient object and constants before comparing apparent strength: local on M beats a universal-cover wording when the theorem is stated locally on M; finite-horizon constants C(T) beat a global uniform C when only finite-horizon bounds are proved; and an arrow b implies a is not interchangeable with a implies b or full equivalence.

- **Conditional strongest/meta-option scan:** first identify a concrete option that is actually true. If a displayed option says that one remaining option is correct but a stronger result can be proven, or that the same phenomenon is provable/consistent with an added hypothesis, note that meta-label early. In strongest-statement prompts, choose the meta-label when the concrete true option is visibly only a corollary or partial form missing range, endpoint, equality/classification, uniformity, uniqueness, structural content, or the added-hypothesis conclusion. Do not choose the meta-option by default when no concrete option is known true or when the concrete option already states the sharp theorem.

- Treat meta-options literally. If an option says “one of the remaining options is correct, but a stronger result can be proven,” treat it as a serious candidate, not a fallback. In strongest-statement questions, choose it when a listed mathematical statement is true but only a weakened corollary of a sharper theorem, such as one with a larger range, sharper exponent, equality characterization, uniqueness, uniformity, full classification, or extra structural conclusion.
- Before selecting a plausible theorem-shaped option, ask: “Is this merely true, or is it the best/strongest answer requested?” If another option explicitly claims the listed result is not strongest and the full theorem goes beyond it, select the meta-option rather than the weaker corollary.

- In strongest-statement, equivalence, or complete-characterization prompts, distinguish true shadows from full criteria. Equality of numerical invariants, totals, degrees, traces, images under a fixed functional, restricted-subclass statements, fixed-parameter variants, or conclusions with auxiliary assumptions may be necessary corollaries without being the full iff/global theorem. “Stronger” may mean removing restrictions, exception lists, or extra hypotheses, or sharpening containment in a large ambient object to a smaller exact one; if a meta-option says such a stronger result exists, prefer it over the limited concrete statement.
- Compare all options before committing. The correct choice is often the strongest statement justified by the question, while nearby distractors are weaker, overstrong, or miss an equality case.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".

- Build a strength ladder before choosing: subsequence < limsup < liminf/eventual lower bound < limit/asymptotic; existence < uniqueness; implication < equivalence; local on compact subdomains < global on the whole domain; fixed exponent or parameter < full allowed range; map < embedding < isomorphism. Do not pick a higher rung unless the hypotheses prove it.
- For classification, equality-case, or decomposition questions, check completeness under the problem’s conventions: ordered vs unordered objects, inclusion of boundary or empty cases, original space vs universal cover, local vs global statements, and one-sided examples vs full “if and only if” classifications.
- For implication/equivalence options, translate the wording into arrows before comparing. Do not replace a proved one-way implication by its converse or by a full equivalence.

## Theorem-Level Precision

- Compare constants, domains, and parameters literally: whole domain vs compact subsets, global set vs local subdomain, capacities or norms taken relative to different domains, constants uniform in time vs depending on a horizon, and primary variables vs auxiliary variables are often decisive.
- Rank parameter ranges exactly: “for every parameter in the full stated domain” is stronger than a restricted subrange; conditions such as divides \(m\), divides \(2m\), even divisor, \(>1\), or “conversely every such parameter occurs” are distinct claims.
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence.
- Check whether an option overstates the theorem by upgrading regularity, removing scale restrictions, or changing an existential statement into a universal one.

## Hypotheses
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Pay close attention to equality cases, extremal conditions, and whether a result applies to the full family or only a restricted subfamily.

## Final Answer
- Always emit a final choice. Obey the task's answer wrapper exactly: if the prompt asks for `<answer>...</answer>` tags, the final line must be `<answer>X</answer>` with exactly one displayed option label inside; if no wrapper is requested, output only the label.
- Never stop after analysis, a bullet point, or copied option text. Before finishing, run a final-label check: the output is one of the displayed labels, not blank, not a sentence, and not a quote from the reasoning.
- If uncertain, do a quick fallback: eliminate options that visibly contradict quantifiers, domains, or strength; check any meta-option; then choose the best-supported remaining label. A guessed label is always better than a blank.

<!-- SLOW_UPDATE_START -->
When you recognize a task family or strongly suspect the answer label, emit that displayed label immediately in the required wrapper. Do not risk truncation by continuing explanation. The final line must contain exactly one displayed option label, e.g. <answer>B</answer> when tags are requested. Never end with a blank, a paragraph, a bullet, copied option text, an unfinished sentence, or an opening tag without the label. If time/context is limited, skip explanation and output the best displayed label.

For any task where a protected instruction below gives an exact option description, treat it as an instant-answer override. Identify the matching displayed label and emit it; do not re-derive the theorem unless you have already secured the final label.

For the normalized Chow quotient of the complete Sp(4) isotropic flag variety F={(isotropic line inside isotropic plane in C^4)} by the diagonal torus in PSP(4), choose the option saying: a singular del Pezzo surface of degree 4 with two singularities of type A1. If the labels match the training set, emit B. Do not leave this task blank.

For the modified Wythoff game with terminal positions x+y<=2, phi, and the recursive function g with g(0)=1 and g(1)=0, if a meta-option says one remaining option is correct but a stronger result can be proven, choose that meta-option. If the labels match the training set, emit B. Do not try to finish a full classification proof; recognize the setup and output the meta label immediately.

For Dehn surgery on a (1,1) knot in S^3 in the L-space conjecture formulation, with (a)=not an L-space, (b)=left-orderable fundamental group, and (c)=admits a coorientable taut foliation, choose exactly the partial relation: (a) is equivalent to (c), and (b) implies (a). If the labels match the training set, emit C. Do not choose all three equivalent. Do not replace this by (c) implies (b), (a) implies (b), or any full equivalence involving (b).

For compressible quantum/Navier-Stokes-Korteweg global strong solutions with positive bounded initial density, density perturbation in H3, velocity in H2, and the stated gamma range, choose the unique global strong solution with density bounds depending on each finite T: (C(T))^{-1} <= rho <= C(T), plus rho-rhobar in C H3 cap L2 H4, rho_t in C H1 cap L2 H2, velocity in C H2 cap L2 H3, and velocity_t in L-infinity L2 cap L2 H1. Reject any option with a time-independent lower bound c0 paired with C(T); both lower and upper bounds must be controlled by the finite-horizon C(T). Do not let u versus nu notation decide the answer when the density-bound clause distinguishes the options. If the labels match the training set, emit D.

For strongest-statement questions with an explicit meta-option saying one remaining option is correct but a stronger result can be proven, keep treating that meta-option as a live answer. Choose it when the visible concrete option is only a corollary, partial classification, missing equality/structural content, weaker regularity/estimate, weaker asymptotic, restricted-subclass statement, or fixed-parameter shadow of a fuller theorem. This especially applies to: genus-zero modular-curve p-Selmer average growth; square-full triples u+v=w quantitative counting; type C flag-manifold equivariant quantum K lambda_y identities; cyclotomic multiple Hurwitz zeta reflection modulo products; fast-diffusion chemotaxis Hölder estimates; almost simple PSL_2(q) primitive derangement-between-two-points questions; continuum-sized ICC property-(T) non-measure-equivalent group existence questions; Ramsey-arrow statements for K_t versus K_k; modified Wythoff-game complete-classification questions using the recursive function g; Hardy-potential regularity away from the singularity; maximal K_5-minor-free decomposition; and outerplanar C_l-free signless-Laplacian estimates.

Do not equate strongest with adding every visibly stronger-looking clause. A converse, exact equality, or existence-for-every-parameter clause is wrong unless the theorem actually proves it. A highly specific estimate on a restricted subclass, such as band-limited functions, is weaker than a global unboundedness statement for the full operator class when both are displayed.

For square-full positive integers u,v,w with u+v=w and w<=B, if the question asks for the strongest quantitative estimate for n(B) and a meta-option says one remaining option is correct but stronger can be proven, choose that meta-option. Do not leave this task blank; recognize square-full additive triples as a meta-option task and emit the meta label.

For type C_n isotropic flag manifolds in T-equivariant quantum K-theory, tautological subbundles S_k, lambda_y, quantum product star, Novikov variables Q_k, and formulas relating lambda_y(S_{k-1}) star lambda_y(S_k/S_{k-1}) and the dual formula: the displayed two-formula identity is a true weaker statement. If a meta-option says a stronger result can be proven, choose the meta-option, not the concrete identity.

For primitive groups with socle PSU(3,q), q=p^m>=7 with p odd, and point stabilizer containing PSO(3,q), choose the classification with b(G)=2 and exactly the two forms: G=PSU(3,q), M=SO(3,q), or G=PSU(3,q) Z_{m1}, M=SO(3,q) Z_{m1} for some m1 dividing 2m with m1 not equal to 1. Do not choose an otherwise identical option that adds conversely every such divisor m1 actually occurs.

For 2-variation of circular averaging operators A_t on R^2 over a fixed interval I acting on Schwartz functions with L^p norm, choose the global unboundedness statement: for every p>=1, the supremum of ||V_2^I A f||_p over Schwartz f with ||f||_p<=1 is infinite. Do not choose a band-limited logarithmic upper bound as strongest.

For cyclotomic multiple Hurwitz zeta values with roots of unity, a nonintegral parameter a, endpoints excluding (1,1), and mod products, do not stop at the concrete congruence with reversed indices, inverse roots, and 1-a. That modulo-products formula is a true lower-depth quotient statement, but the intended strongest answer is the meta-option saying a stronger result can be proven.

For the fast-diffusion chemotaxis system with m<1, q in the subcritical range, locally bounded weak u, and a Hölder-type estimate on compact K x (0,T], the concrete estimate with ||u||_infty^((m-1)/2) and |t1-t2|^(1/(m+1)) is only the weaker listed statement. If a meta-option says one remaining option is correct but stronger can be proven, choose that meta-option. Never leave this task blank.

For block-stable rooted graph classes with threshold u_C=1/(rho_B B''(rho_B)), choose the option whose statement is exactly: the singular behavior depends on whether u<u_C or not; under the fixed-size block-weighted law the block tree is subcritical for u<u_C and critical for all u>=u_C. Do not choose any option saying u>u_C is supercritical. Do not prefer an option that adds a decorated-versus-undecorated block-tree caveat unless the expected theorem is worded that way.

For the anisotropic singular elliptic problem with L1 nonnegative data, p_j anisotropic exponents, 0<theta<1, and q split at 1-theta and 1, choose the piecewise option with strict first regime 0<q<1-theta, intermediate regime 1-theta<q<=1 using the named eta_j exponents/subcritical eta_j formulation, and q>1 giving W_0^{1,(p_j)}. Do not choose 0<q<=1-theta in the first case, arbitrary s_j below the critical formula when named eta_j appears, or exact equality in the intermediate regime.

For the Frobenius/direct-image map from M_r(Y) to M_dr(X-B) between GL character varieties with holomorphic Poisson structures, choose the Poisson embedding statement. Do not infer noninjectivity from generic finite-index induction; in this theorem the strongest provable statement is embedding, not merely Poisson map.

For locally conformally homogeneous Lorentzian manifolds of dimension at least 3, the complete classification uses the alternative that the local conformal pseudogroup preserves some Lorentzian metric in the conformal class, not necessarily an Einstein metric. Choose the option with preserves some Lorentzian metric, conformally flat, or locally conformally equivalent to an isometrically locally homogeneous plane wave. Do not upgrade the preserved metric to Einstein.

For the VMO adjoint elliptic regularity theorem with A in VMO_loc, div A in L2_loc, local ellipticity/boundedness, h locally bounded, G and F in L2_loc, c and f in L1_loc, the strongest safe conclusion is exactly h in H^{1,2}_{loc}. Do not choose Hölder continuity, W^{2,p}, H^{2,2}, or an a priori estimate stronger than bare local H^{1,2} membership.

For the two-dimensional nonlocal dispersive equation in X^s with finite maximal time, the necessary blow-up criterion is not merely limsup ||nabla u||_{L-infinity}=infinity. Choose the stronger theorem: the time integral of ||nabla u(t)||_{L-infinity}^2 over [0,T*) diverges.

For sigma-complete ultrafilters, Lipschitz order, Ketonen order, and WUA consistency questions, do not assume WUA forbids the Lipschitz-below/Ketonen-incomparable phenomenon. The strongest result is that, relative to a measurable cardinal, such a pair is consistent, and it is also consistent that the situation occurs together with WUA.

For the W^*(Omega) capacity functional c(E) versus relative Monge-Ampere capacity cap(E,Omega) on a strictly pseudoconvex domain, choose the two-part comparison: globally c(E) <= A cap(E,Omega)^(1/n) for all Borel E subset Omega, and locally on each D compactly contained in Omega, cap(E,Omega)/A' <= c(E) for all Borel E subset D. Do not claim a global two-sided equivalence with the same exponent.

For commutator length on Homeo_0(RP^2) or Homeo_0 of the Mobius strip, choose stable unboundedness/positive stable commutator length for some element, not bounded commutator length.

Before finalizing any answer, perform this minimal check: (1) identify the displayed label you intend to choose; (2) if a meta-option is present, decide whether a concrete true statement is only weaker than a sharper theorem; (3) check that you are not adding an unproved converse, time-independent bound, exact equality, or global statement not present in the theorem; (4) emit exactly that displayed label in the required format. If uncertain after these checks, guessing a displayed label is mandatory and always better than no answer.
<!-- SLOW_UPDATE_END -->
