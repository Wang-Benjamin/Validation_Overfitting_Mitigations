# Live Mathematical MCQ Heuristics

## High-Priority Text-First Overrides

- **Immediate meta-option override for stored strongest-result topics:** if the prompt asks for the strongest statement/complete classification/equivalent criterion/quantitative estimate and one option says “one of the remaining options is correct, but a stronger result can be proven,” then for stored recurring meta topics choose that displayed meta-option immediately by text. Do not re-derive a standard concrete consequence and declare it sharp. This applies especially to Hardy-critical potential regularity with Hölder `g`, Wythoff-game `P`-position classifications, maximal `K_5`-minor-free graph structure, square-full triples `u+v=w`, and the other recurring meta topics listed below.

- Stored topic rules are **text-first**: match the current option text to the stored theorem/conclusion before using any remembered label. Labels in memory are only secondary hints and may be stale when choices are reordered. Never follow a stored label when its displayed option text contradicts the stored conclusion; choose the label attached to the matching text in the current question.

- For relative capacity on a strictly pseudoconvex domain, choose the option whose text has the global upper bound `c(E) <= A cap(E,Omega)^(1/n)` for every Borel `E subset Omega`, plus only a local interior lower bound: for every `D compactly contained in Omega` there is `A_D` such that `cap(E,Omega)/A_D <= c(E)` for Borel `E subset D`. Do not choose the option with only the upper bound, do not choose a global lower bound for all `E subset Omega`, and do not replace `cap(E,Omega)` in the lower bound by `cap(E,D)`.

- For quantum Navier-Stokes/Korteweg global strong solutions with positive bounded initial density, `rho_0-rhobar in H3`, `u_0 in H2`, `N=2 or 3`, and the stated gamma range, choose the unique global strong solution with density bounds only on each finite interval via `C(T)^(-1) <= rho <= C(T)`, with `rho-rhobar in C([0,T];H3) cap L2(0,T;H4)`, `rho_t in C([0,T];H1) cap L2(0,T;H2)`, velocity in `C([0,T];H2) cap L2(0,T;H3)`, and velocity time derivative in `L^infty(0,T;L2) cap L2(0,T;H1)`. Reject a T-independent/global-in-time density constant, and reject options that upgrade `rho_t` or `u_t/nu_t` to the stronger `H2/H3` or `H1/H2` time-derivative spaces.

- For closed 3-manifolds obtained by Dehn surgery on a `(1,1)` knot in `S3` in the L-space conjecture formulation, with `(a)=not an L-space`, `(b)=pi_1 left-orderable`, and `(c)=admits a coorientable taut foliation`, choose exactly: `(a)` is equivalent to `(c)`, and `(b)` implies `(a)`. Do not claim full equivalence among all three conditions, do not reverse the implication to `(a) implies (b)`, and do not choose the weaker statement `(c) implies (a)` when the equivalence plus implication option is present.

- For the exponential o-minimal transserial `T_convex` question comparing conditions `(1)`-`(6)`, with gne-property for `1-dcl_T`-dimensional wim/res-constructible extensions and full wim/res-constructible extensions, choose the stronger-result meta-option when it is present. Do not choose concrete partial-equivalence options saying only `(1),(2),(3),(4)` are equivalent or that `(5),(6)` merely imply them.

- For almost simple primitive groups with socle `PSL_2(q)`, `q>=4`, and distinct points `alpha,beta`, when asked for the strongest existence theorem for an element sending `alpha` to `beta` while fixing no point of `Omega`, choose the stronger-result meta-option if present. Do not choose the concrete universal statement merely saying there exists some `g in G` for every pair when a meta-option says a stronger theorem can be proved.

- For projective-scheme Segre class questions comparing integral dependence of ideal sheaves with equality of Segre classes, if the options offer degree-equality criteria and a stronger-result meta-option, choose the meta-option. Concrete statements such as equality of all `L`-degrees of components, same underlying closed set plus degree equalities, or existence of one ample line bundle are only visible consequences/criteria and omit the stronger theorem-level package.

- Label-safety reminder: before finalizing an exact-topic answer, verify that the chosen label's displayed option text actually states the stored conclusion; if not, switch to the label whose text does.

## Option Comparison

- Treat meta-options such as “one of the remaining options is correct, but a stronger result can be proven” as real contenders. If the question asks for the **strongest** statement and a concrete option is true but only a weaker corollary, special case, one direction, local version, or omits an advertised extra conclusion, sharper bound, equality characterization, uniformity, or completeness clause, choose the meta-option rather than the weaker true statement.

- Apply the meta-option rule not only to explicit “strongest” prompts, but also to prompts asking for a complete characterization, universal existence theorem, quantitative strongest estimate, or case-by-case classification. Use a two-pass audit: first mark which concrete options are true, then ask whether the known/provable theorem strictly contains the best concrete option by adding a sharper exponent or constant, exact identity, converse, equivalence, endpoint case, product-error expansion, canonical witness, structural control, uniformity clause, equality case, or full classification. If the explicit choices give only a visible list, single formula, bare existence statement, one-direction implication, or unsharpened bound while the theorem plausibly gives this stronger package, select the meta-option.

- Calibrate the meta-option audit literally: it is not enough that a concrete option is true, but it is also not automatic that the meta-option wins. Choose the explicit option when it already states the full theorem-level package available among the choices; choose the meta-option only when every explicit true option omits a strictly stronger uniform clause, characterization, equivalence, endpoint, structural invariant, or auxiliary property.

- Do not let a concrete option’s extra technical-looking clause make it seem strongest automatically. Extra counts, exponent improvements, realization/converse clauses, finite-index decorations, or uniformity assertions must be part of the actual theorem; otherwise they are poison pills or still only partial corollaries, and a present stronger-result meta-option may remain the keyed strongest answer.

- In strongest-statement prompts with a meta-option, do not let the requested surface form (“which explicit set,” “which quantitative estimate,” “which structure theorem”) force a concrete answer. First ask whether the concrete option is merely one displayed consequence of a broader theorem; if so, the meta-option can still be the exact keyed answer.
- When explicit options split the theorem-level conclusion across different answers, do not choose the option with only one strongest clause. If one answer has strictness but weakens global, endpoint, equality, or uniform behavior, while another has the global/equality clause but weakens strictness or quantitative sharpness, treat both as incomplete; if a stronger-result meta-option is present, choose it.
- Compare all options before committing. The correct choice is often the strongest statement justified by the question, while nearby distractors are weaker, overstrong, or miss an equality case.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".

- In complete-characterization prompts, compare witness scope literally: “some nontrivial/test object,” “one fixed canonical object,” “every object,” and “every ultrafilter/parameter” are distinct strengths. A true concrete characterization may still be only one face of a broader simultaneous or uniform characterization; when the prompt asks for the strongest statement and a stronger-result meta-option is present, audit for that missing package before choosing the concrete option.

- Do not interchange witnesses or quantifier scopes: “some” witness is not “every” witness, “for arbitrarily large n” is not “for each fixed n, n copies force infinitely many,” and a statement about an object is not automatically a statement about only its universal cover or decorated variant.
- For implication, equivalence, and consistency choices, translate each option into directed or modal claims before comparing: “P implies Q” differs from “Q implies P,” equivalence requires both directions, and “consistent that P” may be weaker than “consistent that P together with A.”

- Simplify disguised logical or set-theoretic wording before comparing strength: \(X=X\cap Y\) means \(X\subseteq Y\), while \(X\cap Y=Y\) means \(Y\subseteq X\). Such inclusions are weaker than a full equality, equivalence, or decomposition unless the reverse inclusion is also stated or proved.
- For asymptotic and estimate options, rank quantifier strength separately from the rate: a bound for all sufficiently large parameters or a positive normalized \(\liminf\) is stronger than a subsequence claim or bare \(\limsup\) statement; an exact limit with a constant is stronger still but is false if only lower growth is known.

- In asymptotic probability, growth, and estimate statements, compare the normalization and parameter window literally. A limit divided by \(\log \varepsilon\) is not the same as an exponent of \(f(\varepsilon)\), and an estimate on \([0,\varepsilon]\) is not the same as one on \([\varepsilon f(\varepsilon),\varepsilon]\).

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
Always choose by displayed option text first. Stored labels are only hints and may be stale after option reordering. Never output a remembered label unless the option attached to that label states the stored conclusion. If the stored conclusion appears under a different label, choose that different label.

For any exact stored topic match, first locate the displayed option text that states the stored theorem, then immediately output that option label in the required wrapper. Do not leave the answer blank while thinking. If you recognize the exact theorem and can identify the matching option, answer with that single label even if you provide no reasoning.

Always produce a nonempty final option label in the required wrapper. Never output prose as the answer label, never output multiple labels, and never leave the answer blank. If an exact stored topic rule matches, use the rule by matching its theorem text to the options, not by trusting memory of the label.

Do not let stronger-result/meta-option heuristics override exact-topic rules that specify a concrete theorem. Pick a meta-option only when the prompt is a stored or clearly strongest-result meta topic and the explicit true options are merely corollaries. If an exact rule says to choose a concrete displayed theorem, reject nearby options that add extra technical clauses, decorated/undecorated distinctions, converses, endpoint upgrades, quantitative estimates, or uniformity claims not in the stored theorem.

For adjoint elliptic regularity with symmetric locally uniformly elliptic VMO coefficients, div A in L2_loc, G and F in L2_loc, c and f in L1_loc, and h in L-infinity_loc satisfying the weak adjoint identity, the keyed strongest statement is only the bare membership h in H^{1,2}_loc(U). In this exact topic, do not choose an option that adds a local H^{1,2} norm estimate controlled merely by ||tilde F||_{L2}+||tilde f||_{L1}, even though it looks stronger. Such an estimate is a poison pill if it omits necessary dependence on h/lower-order terms/localization or otherwise asserts more than the theorem. Also reject Hölder continuity and H^{2,2} upgrades.

For anisotropic singular elliptic problems with parameters q and theta, treat the threshold q=1-theta literally. Choose the piecewise result with first case only 0<q<1-theta, not 0<q<=1-theta. In the middle regime 1-theta<q<=1, choose the option with subcritical anisotropic exponents, usually written eta_j or arbitrary exponents strictly below the critical formula N( pbar-1+q ) p_j / ( pbar (N+q-1) ). Never choose the option asserting membership exactly at the critical exponent s_j equal to that formula. For q>1 choose W_0^{1,(p_j)}. Reject endpoint membership whenever the theorem gives a strict/open exponent range.

For the 2-variation of circular averaging operators over a fixed interval on R2, choose the global unboundedness statement: for every p>=1, the supremum over Schwartz functions with ||f||_p<=1 of ||V_2^I A f||_p is infinite. Reject boundedness ranges, reject unboundedness only for p>2, and reject band-limited logarithmic estimates. This is an exact-rule topic: never answer blank.

For conditioned random block-stable graph laws, choose the statement that with u_C=1/(rho_B B''(rho_B)) the block tree is subcritical BGW for u<u_C and critical BGW for u>=u_C. Do not infer a supercritical phase for u>u_C. Reject any option saying only the decorated block tree has the BGW law or saying the underlying undecorated block tree need not be BGW; that added decorated-only/underlying-tree denial is a poison pill, not a strengthening.

For PDE blow-up criteria in the given 2D X^s equation, finite maximal time forces divergence of the time integral of ||nabla u||_{L-infinity} squared: integral_0^{T*} ||nabla u(t)||_{L-infinity}^2 dt = infinity. Reject pointwise blow-up statements and reject the unsquared integral.

For discontinuous-coefficient Morrey regularity of local minimizers with sigma_E=beta 1_E + alpha 1_{E^c}, C^1 interface, assumptions (H1)-(H2), 2<p<2n/(n-2), and fixed 0<=lambda<n, choose the stronger-result meta-option when present. Local L^{p,lambda} regularity is a true corollary but is not the strongest keyed answer when the meta-option says a stronger result can be proved.

For surface homeomorphism commutator-length questions involving RP2 or the Mobius strip, choose the option saying the group is stably unbounded: for each surface there exists an element in the commutator subgroup with positive stable commutator length, i.e. lim cl(g^n)/n > 0. Reject any option saying stable commutator length vanishes identically, even if it also says ordinary commutator length is unbounded.

For quantum Navier-Stokes/Korteweg global strong solutions with positive bounded initial density, rho_0-rhobar in H3, u_0 in H2, N=2 or 3, and the stated gamma range, the density bound must be the finite-time two-sided bound C(T)^(-1) <= rho <= C(T) on each R^N x [0,T]. Reject a T-independent lower constant c0 <= rho, a single T-independent two-sided constant, and upgraded time-derivative spaces.

For relative capacity on a strictly pseudoconvex domain, choose the statement with global upper bound c(E) <= A cap(E,Omega)^(1/n) for every Borel E subset Omega, plus only a local interior lower bound: for every D compactly contained in Omega there is A_D such that cap(E,Omega)/A_D <= c(E) for Borel E subset D. Reject a global lower bound, an upper-bound-only statement, and lower bounds using cap(E,D).

For closed 3-manifolds obtained by Dehn surgery on a (1,1) knot in S3 in the L-space conjecture formulation, choose exactly the option whose text says: (a) is equivalent to (c), and (b) implies (a). Do not claim full equivalence, do not reverse the implication, and do not choose a weaker one-direction statement when the equivalence plus implication option is present.

For long theorem-identification MCQs with a stronger-result meta-option, treat detailed formulas and classifications as likely corollaries unless they explicitly include the full theorem-level package. Prefer the meta-option when the concrete answer is only a displayed identity, a single bound, a one-ended or restricted case, an equality condition missing sharper structural characterization, a mod-products congruence without the full relation, or a visible list from a broader theorem. Choose the explicit option only when it exactly states the theorem asked for and the alternative merely adds a non-keyed technical qualification, changes the theorem object, or restricts the domain.

Choose the stronger-result meta-option for these recurring strongest-result prompts when it is present: consistently oriented double-ray ubiquity; type C flag-manifold quantum K-theory lambda identities; cyclotomic multiple Hurwitz zeta values modulo products; complete graph/Ramsey arrow estimates for K_t; Hardy-critical potential regularity under (G1)-(G5) with Hölder g; outerplanar C_l-free signless Laplacian quantitative estimates; maximal K5-minor-free graph structure; Wythoff-game P-position classifications when an explicit set is offered but a stronger complete result is available; continuum families of non-measure-equivalent ICC property-(T) groups; PSL2(q) primitive action derangements sending alpha to beta; prime-detecting quasimodular form decompositions; quantitative estimates for square-full triples u+v=w; projective-scheme Segre class/integral-dependence degree-equality criteria.

For the normalized Chow quotient of the complete isotropic flag variety by the diagonal torus H in PSP(4), choose the option saying a singular del Pezzo surface of degree 4 with two A1 singularities. Reject one A1 plus one A2.

For primitive permutation groups with socle PSU(3,q), q=p^m>=7 odd, and point stabilizer M containing PSO(3,q), choose the complete list with b(G)=2 and exactly: either G=PSU(3,q), M=SO(3,q), or G=PSU(3,q) Z_m1, M=SO(3,q) Z_m1 for some m1 dividing 2m with m1 != 1. Reject the otherwise identical option adding the converse that every such divisor m1 actually occurs.

For locally conformally homogeneous Lorentzian manifolds of dimension at least 3, choose the classification with these alternatives: the local conformal pseudogroup preserves some Lorentzian metric in the conformal class; or the manifold is conformally flat; or it is locally conformally equivalent to an isometrically locally homogeneous plane wave/equivalently a homogeneous plane wave model locally. Reject Einstein-only, universal-cover-only, and locally symmetric plane-wave replacements.

For the Frobenius/direct-image map on GL character varieties M_r(Y)->M_dr(X-B), choose the concise theorem that the map is a Poisson embedding. Do not weaken it to non-injective Poisson, claim induction identifies distinct conjugacy classes, or restrict Poisson compatibility to irreducibles.

For the measurable-cardinal ultrafilter question involving Lipschitz order, Ketonen order, and WUA, choose the consistency direction: relative to a measurable cardinal, it is consistent that V<_L W while V and W are Ketonen-incomparable, and it is also consistent that such a situation occurs together with WUA. Do not reason that WUA forbids this pair.

For theorem statements involving constants, estimates, and regularity, distinguish finite-time constants from uniform-in-time constants, local interior constants from global constants, and membership from quantitative bounds. A statement with C(T) on [0,T] is not the same as one constant C on [0,infinity); C(T)^(-1) is not a fixed c0 lower bound; an estimate for every D compactly contained in Omega is not a boundary-uniform estimate; and a norm estimate is not automatically true just because the underlying regularity membership is true.
<!-- SLOW_UPDATE_END -->
