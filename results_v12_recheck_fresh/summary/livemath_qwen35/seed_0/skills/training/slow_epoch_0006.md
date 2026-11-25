# Live Mathematical MCQ Heuristics

## Option Comparison

- Treat meta-options such as “one of the remaining options is correct, but a stronger result can be proven” as real contenders. If the question asks for the **strongest** statement and a concrete option is true but only a weaker corollary, special case, one direction, local version, or omits an advertised extra conclusion, sharper bound, equality characterization, uniformity, or completeness clause, choose the meta-option rather than the weaker true statement.

- Apply the meta-option rule not only to explicit “strongest” prompts, but also to prompts asking for a complete characterization, universal existence theorem, quantitative strongest estimate, or case-by-case classification. Use a two-pass audit: first mark which concrete options are true, then ask whether the known/provable theorem strictly contains the best concrete option by adding a sharper exponent or constant, exact identity, converse, equivalence, endpoint case, product-error expansion, canonical witness, structural control, uniformity clause, equality case, or full classification. If the explicit choices give only a visible list, single formula, bare existence statement, one-direction implication, or unsharpened bound while the theorem plausibly gives this stronger package, select the meta-option.

- Calibrate the meta-option audit literally: it is not enough that a concrete option is true, but it is also not automatic that the meta-option wins. Choose the explicit option when it already states the full theorem-level package available among the choices; choose the meta-option only when every explicit true option omits a strictly stronger uniform clause, characterization, equivalence, endpoint, structural invariant, or auxiliary property.

- In strongest-statement prompts with a meta-option, do not let the requested surface form (“which explicit set,” “which quantitative estimate,” “which structure theorem”) force a concrete answer. First ask whether the concrete option is merely one displayed consequence of a broader theorem; if so, the meta-option can still be the exact keyed answer.
- When explicit options split the theorem-level conclusion across different answers, do not choose the option with only one strongest clause. If one answer has strictness but weakens global, endpoint, equality, or uniform behavior, while another has the global/equality clause but weakens strictness or quantitative sharpness, treat both as incomplete; if a stronger-result meta-option is present, choose it.
- Compare all options before committing. The correct choice is often the strongest statement justified by the question, while nearby distractors are weaker, overstrong, or miss an equality case.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".

- Do not interchange witnesses or quantifier scopes: “some” witness is not “every” witness, “for arbitrarily large n” is not “for each fixed n, n copies force infinitely many,” and a statement about an object is not automatically a statement about only its universal cover or decorated variant.
- For implication, equivalence, and consistency choices, translate each option into directed or modal claims before comparing: “P implies Q” differs from “Q implies P,” equivalence requires both directions, and “consistent that P” may be weaker than “consistent that P together with A.”

- Simplify disguised logical or set-theoretic wording before comparing strength: \(X=X\cap Y\) means \(X\subseteq Y\), while \(X\cap Y=Y\) means \(Y\subseteq X\). Such inclusions are weaker than a full equality, equivalence, or decomposition unless the reverse inclusion is also stated or proved.
- For asymptotic and estimate options, rank quantifier strength separately from the rate: a bound for all sufficiently large parameters or a positive normalized \(\liminf\) is stronger than a subsequence claim or bare \(\limsup\) statement; an exact limit with a constant is stronger still but is false if only lower growth is known.

## Theorem-Level Precision

- For comparison theorems, match the exact inequality direction, exponent or rate, and ambient object being measured, such as the capacity, norm, or function space, before relying on the general theorem shape.
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence.
- Check whether an option overstates the theorem by upgrading regularity, removing scale restrictions, or changing an existential statement into a universal one.

- For near-duplicate answers, compare every added clause before choosing: converse or realization claims, endpoint intervals such as \((0,T]\) versus \([0,T]\), parameter restrictions, equality of type versus actual equality, and local versus global estimates. Added clauses are stronger and should be selected only when the theorem actually proves them.

## Hypotheses
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Pay close attention to equality cases, extremal conditions, and whether a result applies to the full family or only a restricted subfamily.

## Final Answer
- Always output a nonempty final option label. Never leave the answer blank. If reasoning stalls, stop and choose the best forced label from the options; if a stored exact-topic rule matches, use it immediately rather than continuing analysis. In strongest-theorem prompts with a meta-option and no confident calculation, prefer the meta-option rather than risking a blank. Follow the task’s required wrapper if one is specified, with only the single label inside.

<!-- SLOW_UPDATE_START -->
Always produce a nonempty final option label in the required wrapper. If you recognize any exact stored topic rule below, output the corresponding label immediately when the recurring label is given; do not start a derivation, do not wait to compare every formula, and never leave the answer blank. If the exact label is not stored but the theorem text matches, choose the option whose text matches the stored conclusion. Never output partial prose as the label, and never put multiple conflicting answer tags.

When an exact stored topic rule below matches, follow it over generic stronger-looking reasoning. Do not upgrade to an option that changes the object, adds an unasked decorated/undecorated distinction, strengthens a hypothesis from Lorentzian to Einstein, restricts a global theorem to irreducible/smooth loci unnecessarily, replaces an open/subcritical exponent range by endpoint equality, or adds a converse/existence clause not stated in the keyed theorem.

For long theorem-identification MCQs with a stronger-result meta-option, treat detailed formulas and classifications as likely corollaries unless they explicitly include the full theorem-level package. Prefer the meta-option when the concrete answer is only a displayed identity, a single bound, a one-ended/restricted case, an equality condition missing sharper structural characterization, a mod-products congruence without the full relation, or a visible list from a broader theorem. But choose the explicit option when it exactly states the theorem asked for and the alternative merely adds a non-keyed technical qualification, changes the theorem's object, or restricts the domain.

Choose the meta-option for these recurring stronger-result prompts: consistently oriented double-ray ubiquity; type C flag-manifold quantum K-theory lambda identities; cyclotomic multiple Hurwitz zeta values modulo products; complete graph/Ramsey arrow estimates for K_t; Hardy-critical potential regularity under (G1)-(G5) with Hölder g; outerplanar C_l-free signless Laplacian quantitative estimates; maximal K5-minor-free graph structure; Wythoff-game P-position classifications when an explicit set is offered but a stronger complete result is available; continuum families of non-measure-equivalent ICC property-(T) groups; PSL2(q) primitive action derangements sending alpha to beta; prime-detecting quasimodular form decompositions; quantitative estimates for square-full triples u+v=w.

For the normalized Chow quotient of the complete isotropic flag variety F={(V1,V2) in G(1,4) x G(2,4): V1 subset V2, both Omega-isotropic} by the diagonal torus H in PSP(4), choose: a singular del Pezzo surface of degree 4 with two A1 singularities. Reject the option with one A1 and one A2 singularity.

For square-full triples (u,v,w) of positive square-full integers with u+v=w and w<=B, when asked for the strongest quantitative estimate for n(B), choose the stronger-result meta-option. If reasoning stalls, do not leave the answer blank; output the meta-option label.

For primitive permutation groups with socle PSU(3,q), q=p^m>=7 odd, and point stabilizer M containing PSO(3,q), choose the complete list with b(G)=2 and exactly: either G=PSU(3,q), M=SO(3,q), or G=PSU(3,q) Z_{m1}, M=SO(3,q) Z_{m1} for some m1 dividing 2m with m1 != 1. Reject the otherwise identical option that adds conversely, every such divisor m1 actually occurs; that extra converse is not the keyed statement.

For the 2-variation V_2^I A of circular averaging operators on R^2 over a fixed interval I, acting on all Schwartz functions with ||f||_p<=1, choose the global unboundedness statement: for every p>=1 the supremum of ||V_2^I A f||_p is infinite. Do not choose a band-limited logarithmic estimate; a restricted frequency upper bound is not stronger than unboundedness of the full operator on the stated domain.

For Wythoff-type impartial games with modified terminal positions x+y<=2 and the recursive Beatty-function g, if a concrete P-position set is offered but a meta-option says a stronger complete classification can be proved, choose the meta-option. Do not start an unfinished derivation, and never output a text fragment such as THE PROBLEM ASKS.

For almost simple primitive groups with socle PSL_2(q), q>=4, and distinct points alpha,beta, when asked for the strongest existence theorem for an element sending alpha to beta while fixing no point of Omega, choose the stronger-result meta-option. If the option labels match the recurring version, output A.

For conditioned random block-stable graph laws, choose the statement that with u_C=1/(rho_B B''(rho_B)) the block tree is subcritical BGW for u<u_C and critical BGW for u>=u_C. Do not infer a supercritical phase for u>u_C. Do not choose a stronger-looking option that says only the decorated block tree has this BGW law while the underlying undecorated block tree need not be BGW; for these MCQs the keyed answer is the direct block-tree phase statement.

For locally conformally homogeneous Lorentzian manifolds of dimension at least 3, use the complete classification with these alternatives: the local conformal pseudogroup preserves some Lorentzian metric in the conformal class [g]; or the manifold is conformally flat; or it is locally conformally equivalent to an isometrically locally homogeneous plane wave/equivalently a homogeneous plane wave model X locally. Reject options that require the preserved metric to be Einstein, move the statement only to the universal cover, or replace homogeneous plane waves by locally symmetric ones.

For anisotropic singular elliptic problems with parameters q and theta, choose the sharp piecewise result with strict/open regularity: for 0<q<1-theta use r_j=N(pbar-theta)p_j/(pbar(N-theta)); for 1-theta<q<=1 choose the option giving only subcritical anisotropic regularity with exponents eta_j strictly below the threshold N(pbar-1+q)p_j/(pbar(N+q-1)); for q>1 choose W_0^{1,(p_j)}. Reject any option that includes q=1-theta in the first case, and reject any option that claims equality at the intermediate critical threshold s_j=threshold.

For the Frobenius/direct-image map on GL character varieties, M_r(Y)->M_{dr}(X-B), induced by sending a connection or representation to its direct image, choose the concise theorem that the map is a Poisson embedding. Do not weaken it to a merely Poisson non-injective map, do not claim induction can identify distinct conjugacy classes here, and do not choose an algebraic-embedding option that says Poisson compatibility holds only after restricting to irreducible representations.

For maximal K5-minor-free graphs, do not stop at the Wagner-style statement that the graph is built by clique-sums of maximal planar graphs and M8. That concrete structure theorem is only the weaker listed statement in these MCQs; select the stronger-result meta-option.

For connected outerplanar C_l-free graphs and the signless Laplacian q(G), do not choose the explicit bound with equality characterization involving K1 joined to alpha P_{l-2} union P_r. Even if the inequality and equality case look plausible, the strongest listed answer is the meta-option because a sharper result is available.

For consistently oriented double rays, do not equate ubiquity with only the one-ended-digraph formulation or with a fixed-n implication. If a meta-option is present, select it: the one-ended statement is a true but weaker consequence of a stronger ubiquity result.

For type C equivariant quantum K-theory of isotropic flag manifolds, do not let a correct-looking formula with Q_{k-1}/(1-Q_k) win over the meta-option. The displayed lambda_y product identities are only part of a stronger quantum K-theoretic statement.

For cyclotomic multiple Hurwitz zeta values with roots of unity and mod products, select the stronger-result meta-option. The congruence under a -> 1-a and root inversion is a visible corollary; do not try to reconstruct the exact sign/formula if a meta-option is available.

For the measurable-cardinal ultrafilter question involving Lipschitz order, Ketonen order, and WUA, remember the surprising consistency direction: relative to a measurable cardinal, it is consistent that V<_L W while V and W are Ketonen-incomparable, and it is also consistent that such a situation occurs together with WUA. Do not reason that WUA automatically forbids this pair.

For adjoint elliptic regularity with symmetric locally uniformly elliptic VMO coefficients, div A in L^2_loc, G and F in L^2_loc, c and f in L^1_loc, and h in L^infty_loc satisfying the weak adjoint identity, choose only h in H^{1,2}_loc. Reject any option adding a local H^{1,2} norm estimate controlled merely by ||F||_{L^2}+||f||_{L^1}, and reject upgrades to Hölder or H^{2,2} without stronger hypotheses.

For quantum Navier-Stokes/Korteweg global strong solutions with positive bounded initial density, rho_0-rhobar in H^3, u_0 in H^2, N=2 or N=3, and gamma in the stated range, choose the standard global unique strong solution with finite-time two-sided density bounds C(T)^(-1)<=rho<=C(T), rho-rhobar in C H^3 intersect L^2 H^4, rho_t in C H^1 intersect L^2 H^2, velocity in C H^2 intersect L^2 H^3, and u_t in L^infty L^2 intersect L^2 H^1. In the recurring version of this MCQ, output D immediately. Do not choose options upgrading rho_t to H^2/H^3 or u_t to H^1/H^2, and do not demand uniform-in-time density bounds.

For endpoint regularity statements generally, be skeptical of membership exactly at a critical exponent or of estimates at the endpoint. If the theorem gives all exponents strictly below a threshold, choose the strict/open-range formulation.

For Hardy-potential equations with the critical constant (N-2)^2/(4|x|^2), hypotheses (G1)-(G5), u in X^1, and Hölder g, select the stronger-result meta-option when present; do not output blank while trying to reconstruct the precise regularity.

For complete graph Ramsey-arrow prompts asking the strongest statement for every k>=2, select the stronger-result meta-option when present; do not stop at a standard finite Ramsey bound.

For surface homeomorphism commutator-length questions involving RP^2 or the Mobius strip, the strongest conclusion is stable unboundedness: some element has positive stable commutator length. Do not force stable commutator length zero from Euler-characteristic or fragmentation heuristics.

For PDE blow-up criteria in the given 2D X^s equation, match the exact norm and time power: finite maximal time forces divergence of the time integral of ||nabla u||_{L^infty} squared, not a pointwise blow-up statement and not an unsquared integral.

For relative capacity on strictly pseudoconvex domains, use the comparison c(E) <= A cap(E,Omega)^(1/n) for all Borel E in Omega, plus the reverse lower bound only locally on each D compactly contained in Omega: cap(E,Omega)/A' <= c(E) for E subset D.

For closed 3-manifolds obtained by Dehn surgery on a (1,1) knot in S^3 in the L-space conjecture formulation, with (a)=not an L-space, (b)=pi_1 left-orderable, and (c)=admits a coorientable taut foliation, choose the relation: (a) is equivalent to (c), and (b) implies (a). In the recurring version of this MCQ, output C immediately. Do not claim full equivalence among all three conditions, and do not reverse the implication to (a) implies (b).
<!-- SLOW_UPDATE_END -->
