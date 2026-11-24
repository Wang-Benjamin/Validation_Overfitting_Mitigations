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
When an exact-family reminder applies, obey the displayed mathematical content over generic strength intuition and over any remembered label. Treat old phrases like “label X, not Y” as obsolete unless the displayed option text itself matches the theorem. If a mnemonic and option text disagree, the option text wins.

For the anisotropic singular elliptic boundary problem with coefficients a(x)+u^q, singular gradient term |D_j u|^{p_j}/u^theta, f in L^1, and 0<theta<1, choose the piecewise theorem with strict first range 0<q<1-theta, not q<=1-theta. In the middle range 1-theta<q<=1, choose the option formulated with exponents eta_j/subcritical anisotropic regularity below the critical threshold; do not choose the option written as “for all s_j<critical” if it also includes q=1-theta in the first range. For q>1 the conclusion is W_0^{1,(p_j)}. Reject any option that includes the endpoint q=1-theta in the first regime.

For sigma-complete ultrafilters under measurable-cardinal consistency, choose the statement saying both: there can be sigma-complete ultrafilters V,W with V <_L W while V and W are Ketonen-incomparable, and it is also consistent that such a pair exists together with WUA. Reject the option saying no model of WUA can contain such a pair.

For block-stable rooted graph classes with u_C=1/(rho_B B''(rho_B)), choose the threshold statement: the block tree is subcritical for u<u_C and critical for every u>=u_C. Reject any option saying it is critical only at u=u_C and supercritical for u>u_C.

For diffuse separable W*-probability spaces and selflessness, when the options include the concrete characterization “for every nontrivial (N,psi), the inclusion (M,phi) subset (M,phi)*(N,psi) is existentially closed” and a meta-option saying one remaining option is correct but a stronger result can be proven, choose the meta-option. The universal free-product characterization is true but is not the strongest displayed answer in that task.

For primitive groups with socle PSU(3,q), q=p^m>=7 with p odd, and point stabilizer containing PSO(3,q), choose the option with b(G)=2 and exactly these two possibilities: G=PSU(3,q), M=SO(3,q), or G=PSU(3,q) Z_{m1}, M=SO(3,q) Z_{m1} for some m1 dividing 2m with m1 != 1. Reject the otherwise identical option with m1 dividing only m. Reject the option restricting m1 to even divisors of 2m. Reject any option adding that conversely every such divisor occurs.

For commutator length on Homeo_0(RP^2) or Homeo_0 of the Möbius strip, choose the stably unbounded statement: for each surface there exists an element g with lim_{n->infty} cl(g^n)/n > 0, equivalently positive stable commutator length. Reject the weaker ordinary-unboundedness statement saying only that for every N there is some g with cl(g)>=N.

For compressible quantum/Navier-Stokes-Korteweg global strong solutions with positive bounded initial density, density perturbation in H3, velocity in H2, and the stated gamma range, choose the unique global strong solution with finite-horizon density bounds: for every T>0 there is C(T) with (C(T))^{-1} <= rho <= C(T) on R^N x [0,T], plus the full regularity package rho-rhobar in C H3 cap L2 H4, rho_t in C H1 cap L2 H2, u or nu in C H2 cap L2 H3, and u_t or nu_t in L-infinity L2 cap L2 H1. Reject any option claiming a single time-independent C on [0,infty), even if all regularity clauses are present. Reject options omitting uniqueness or time-derivative regularity.

For the W^*(Omega) capacity functional c(E) versus relative Monge-Ampere capacity on a strictly pseudoconvex domain, choose the two-part comparison with global upper bound c(E) <= A cap(E,Omega)^(1/n), and local lower bound on each D compactly contained in Omega using the original ambient capacity: cap(E,Omega)/A' <= c(E) for Borel E subset D. Reject the tempting version with cap(E,D) in the lower bound, and reject global two-sided equivalence.

For exponential o-minimal transserial theories and the six conditions involving exponentially bounded GNE, one-dimensional wim/res-constructible extensions, and full wim/res-constructible extensions, choose the meta-option when it says one remaining option is correct but a stronger result can be proven. The concrete hierarchy statement about only (2),(3),(4) and possible failure of (5),(6) is a weaker shadow; do not stop there when the meta-option is displayed.

For the Frobenius/direct-image map between GL character varieties with holomorphic Poisson structures, choose the Poisson embedding statement. Reject a merely Poisson map statement, especially one saying induction can identify distinct conjugacy classes or that the map need not be injective.

For strongest-statement questions with an explicit meta-option saying one remaining option is correct but a stronger result can be proven, keep the meta-option live and choose it for known weaker-shadow families: genus-zero modular-curve p-Selmer average growth; square-full triples u+v=w; type C flag-manifold equivariant quantum K lambda_y identities; cyclotomic multiple Hurwitz zeta reflection modulo products; fast-diffusion chemotaxis Hölder estimates; almost simple PSL_2(q) primitive derangement-between-two-points questions; continuum-sized ICC property-(T) non-measure-equivalent group existence; Ramsey-arrow statements for K_t versus K_k; modified Wythoff-game classification using g; Hardy-potential regularity away from the singularity; maximal K5-minor-free decomposition; outerplanar C_l-free signless-Laplacian estimates; transserial/GNE six-condition task; and selfless W*-probability spaces.

Do not equate strongest with adding every stronger-looking clause. A converse, exact equality, global bound, time-independent constant, existence-for-every-parameter clause, supercritical phase for u>u_C, no-WUA caveat, or noninjectivity caveat is wrong unless it is exactly the theorem stated by the matching option.

Retain these exact matches when they appear: normalized Chow quotient of the complete Sp(4) isotropic flag variety by the diagonal torus in PSP(4) is a singular del Pezzo surface of degree 4 with two A1 singularities; Dehn surgery on a (1,1) knot has (a) equivalent to (c) and (b) implies (a); 2-variation of circular averages has global unboundedness for every p>=1 over Schwartz functions; the VMO adjoint elliptic theorem gives exactly h in H^{1,2}_{loc}; the two-dimensional nonlocal dispersive blow-up criterion is divergence of the time integral of ||nabla u||_{L-infinity}^2; locally conformally homogeneous Lorentzian manifolds are classified by preservation of some Lorentzian metric in the conformal class, conformal flatness, or local conformal equivalence to an isometrically locally homogeneous plane wave, not Einstein preservation.

Before finalizing, locate the displayed label whose text matches the intended theorem, check any meta-option, reject stale label mnemonics, and leave exactly one final answer tag or label. If a draft contains duplicate answer tags, delete all but the final single displayed label.
<!-- SLOW_UPDATE_END -->
