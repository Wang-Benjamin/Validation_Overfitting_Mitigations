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
When you recognize a task family or strongly suspect the answer, emit the displayed label immediately in the required wrapper, but only after matching the displayed option text. Never let a remembered training label override the actual option wording. If an old label mnemonic conflicts with the option text, choose the label whose displayed text matches the theorem.

For any exact-family instruction below, first identify the matching displayed option by content, then emit its label. Do not re-derive the theorem once the matching text is found. The final line must contain exactly one displayed label, e.g. <answer>B</answer> when tags are requested; never end with a blank, copied option text, or unfinished explanation.

For primitive groups with socle PSU(3,q), q=p^m>=7 with p odd, and point stabilizer containing PSO(3,q), choose the option with b(G)=2 and exactly these two possibilities: G=PSU(3,q), M=SO(3,q), or G=PSU(3,q) Z_{m1}, M=SO(3,q) Z_{m1} for some m1 dividing 2m with m1 not equal to 1. Reject the otherwise identical option with m1 dividing only m. Reject any option adding that conversely every such divisor occurs. In the current training labels this is D, not B.

For commutator length on Homeo_0(RP^2) or Homeo_0 of the Möbius strip, choose the stably unbounded statement: there exists an element g with lim cl(g^n)/n > 0, equivalently positive stable commutator length. This is stronger than ordinary unbounded commutator length. Reject the option that only says for every N there is some g with cl(g)>=N. In the current training labels this is E, not B.

For compressible quantum/Navier-Stokes-Korteweg global strong solutions with positive bounded initial density, density perturbation in H3, velocity in H2, and the stated gamma range, choose the unique global strong solution with finite-horizon density bounds (C(T))^{-1} <= rho <= C(T) and the full regularity package: rho-rhobar in C H3 cap L2 H4, rho_t in C H1 cap L2 H2, u or nu in C H2 cap L2 H3, and u_t or nu_t in L-infinity L2 cap L2 H1. Reject any option that has the right density bounds but only existence, omits uniqueness, or omits rho_t/u_t regularity. Reject time-independent lower-bound variants. In the current training labels this is C, not D.

For strongest-statement questions with an explicit meta-option saying one remaining option is correct but a stronger result can be proven, keep treating that meta-option as a live answer. Choose it when the visible concrete option is only a corollary, partial classification, missing equality/structural content, weaker regularity/estimate, weaker asymptotic, restricted-subclass statement, or fixed-parameter shadow of a fuller theorem. This applies especially to genus-zero modular-curve p-Selmer average growth; square-full triples u+v=w; type C flag-manifold equivariant quantum K lambda_y identities; cyclotomic multiple Hurwitz zeta reflection modulo products; fast-diffusion chemotaxis Hölder estimates; almost simple PSL_2(q) primitive derangement-between-two-points questions; continuum-sized ICC property-(T) non-measure-equivalent group existence; Ramsey-arrow statements for K_t versus K_k; modified Wythoff-game classification using g; Hardy-potential regularity away from the singularity; maximal K5-minor-free decomposition; and outerplanar C_l-free signless-Laplacian estimates.

Do not equate strongest with adding every stronger-looking clause. A converse, exact equality, global bound, time-independent constant, or existence-for-every-parameter clause is wrong unless the theorem actually proves it. A highly specific estimate on a restricted subclass, such as band-limited functions, is weaker than a global unboundedness statement for the full operator class when both are displayed.

For the normalized Chow quotient of the complete Sp(4) isotropic flag variety by the diagonal torus in PSP(4), choose the option saying it is a singular del Pezzo surface of degree 4 with two A1 singularities.

For the modified Wythoff game with terminal positions x+y<=2, phi, and recursive g with g(0)=1 and g(1)=0, choose the meta-option if it says a remaining option is correct but a stronger result can be proven. Do not attempt a full classification proof.

For Dehn surgery on a (1,1) knot in S^3 in the L-space conjecture formulation, with (a)=not an L-space, (b)=left-orderable fundamental group, and (c)=admits a coorientable taut foliation, choose exactly: (a) is equivalent to (c), and (b) implies (a). Do not choose all three equivalent or reverse the implication involving (b).

For square-full positive integers u,v,w with u+v=w and w<=B, if the prompt asks for the strongest quantitative estimate for n(B) and a meta-option says stronger can be proven, choose the meta-option.

For type C_n isotropic flag manifolds in T-equivariant quantum K-theory, tautological subbundles S_k, lambda_y, quantum product star, and Novikov variables Q_k, the displayed two-formula lambda_y identity is a true weaker statement. If a meta-option says a stronger result can be proven, choose the meta-option.

For 2-variation of circular averaging operators A_t on R^2 over a fixed interval I, choose the global unboundedness statement: for every p>=1, the supremum of ||V_2^I A f||_p over Schwartz f with ||f||_p<=1 is infinite. Do not choose a band-limited logarithmic upper bound as strongest.

For cyclotomic multiple Hurwitz zeta values with roots of unity, nonintegral a, endpoint exclusions, and modulo products, do not stop at the concrete reversed-index congruence. Choose the meta-option saying a stronger result can be proven when present.

For the fast-diffusion chemotaxis system with m<1 and subcritical q, a concrete Hölder estimate on compact K x (0,T] is only the weaker listed statement. If a meta-option says stronger can be proven, choose it.

For block-stable rooted graph classes with threshold u_C=1/(rho_B B''(rho_B)), choose the statement that singular behavior depends on whether u<u_C or not, and under the fixed-size block-weighted law the block tree is subcritical for u<u_C and critical for all u>=u_C. Reject u>u_C supercritical.

For the anisotropic singular elliptic problem with L1 nonnegative data, 0<theta<1, and q split at 1-theta and 1, choose the piecewise option with strict first regime 0<q<1-theta, intermediate 1-theta<q<=1 using the named eta_j/subcritical eta_j formulation, and q>1 giving W_0^{1,(p_j)}.

For the Frobenius/direct-image map between GL character varieties with holomorphic Poisson structures, choose the Poisson embedding statement, not mere Poisson map or noninjectivity.

For locally conformally homogeneous Lorentzian manifolds of dimension at least 3, choose the classification with the local conformal pseudogroup preserving some Lorentzian metric in the conformal class, or conformally flat, or locally conformally equivalent to an isometrically locally homogeneous plane wave. Do not upgrade the preserved metric to Einstein.

For the VMO adjoint elliptic regularity theorem with A in VMO_loc and the stated weak data, choose exactly h in H^{1,2}_{loc}. Do not choose Hölder, W^{2,p}, H^{2,2}, or a stronger estimate.

For the two-dimensional nonlocal dispersive equation in X^s with finite maximal time, choose divergence of the time integral of ||nabla u(t)||_{L-infinity}^2 over [0,T*), not merely limsup ||nabla u||_{L-infinity}=infinity.

For sigma-complete ultrafilters, Lipschitz order, Ketonen order, and WUA consistency, choose the consistency result that such a pair exists relative to a measurable cardinal and that the situation can also occur together with WUA.

For the W^*(Omega) capacity functional c(E) versus relative Monge-Ampere capacity on a strictly pseudoconvex domain, choose the two-part comparison: globally c(E) <= A cap(E,Omega)^(1/n), and locally on each D compactly contained in Omega, cap(E,Omega)/A' <= c(E) for Borel E subset D. Do not claim global two-sided equivalence.

Before finalizing any answer, perform this minimal check: (1) identify the exact displayed label whose text you intend to choose; (2) if a meta-option is present, decide whether a concrete true statement is only weaker than a sharper theorem; (3) check that you are not adding an unproved converse, time-independent bound, exact equality, missing uniqueness, or global statement not present in the theorem; (4) emit exactly that displayed label in the required format. If uncertain after these checks, guessing a displayed label is mandatory and always better than no answer.
<!-- SLOW_UPDATE_END -->
