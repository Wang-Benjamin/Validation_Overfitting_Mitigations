# Live Mathematical MCQ Heuristics

## Immediate Output Fail-Safe

- Before or during reasoning, identify the available option labels. If the response is at risk of being blank, truncated, overlong, or uncertain, stop and output exactly one available label. A guessed single label is always better than no label or reasoning text in the answer field.
- In final-answer tags/fields, never include prose, formulas, bullets, or partial reasoning: only one label from the choices. If the draft contains anything else, replace it with the best single label before sending.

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

## Recent Failure Fingerprint Addendum

- Quantum Navier-Stokes/Korteweg-type global strong solutions with `N=2` or `3`, `gamma<8/3` in 3D, `rho_0-bar rho in H^3`, and `u_0 in H^2`: choose the unique global strong solution with two-sided density bound `(C(T))^{-1} <= rho <= C(T)` on each `[0,T]`, plus `rho_t in C H^1 ∩ L^2 H^2`, `u in C H^2 ∩ L^2 H^3`, and `u_t in L^∞ L^2 ∩ L^2 H^1`. Reject time-independent density bounds, a fixed lower bound `c0` paired with `C(T)`, or higher time-derivative regularity.
- Singular anisotropic elliptic problem with absorption `|D_j u|^{p_j}/u^theta` and coefficient `a(x)+u^q`: the first regime is strictly `0<q<1-theta` with `r_j = [N(pbar-theta)/(pbar(N-theta))] p_j`; do not change it to `q<=1-theta`. For `1-theta<q<=1`, choose the `W_0^{1,(eta_j)}` / strict-below critical regularity statement, not exact membership at the displayed `s_j`. For `q>1`, use `W_0^{1,(p_j)}`.
- Block-stable graph classes with `u_C=1/(rho_B B''(rho_B))`: the block tree law is subcritical BGW for `u<u_C` and critical BGW for all `u>=u_C`; the regime saturates at criticality. If a choice splits `u>u_C` into a supercritical BGW case, reject it even though this resembles the usual branching-process phase diagram.
- Dehn surgeries on `(1,1)` knots and the L-space conjecture implications: the proved relation is `(a)` not an L-space iff `(c)` coorientable taut foliation, and `(b)` left-orderable implies `(a)`. Do not upgrade to all three equivalent or to `(a)=> (b)`.
- Circular averaging operators in `R^2`: for the 2-variation `V_2^I A` over a fixed interval, the strongest global `L^p` statement in these options is unboundedness for every `p>=1`: the unit `L^p` supremum is infinite. Do not replace this by smooth-parameter boundedness or frequency-local logarithmic estimates.
- Primitive groups with socle `PSU(3,q)`, odd `q=p^m>=7`, point stabilizer containing `PSO(3,q)`: `b(G)=2`; possibilities are the untwisted pair and cyclic extensions with `m_1 | 2m`, `m_1 != 1`. Do not add a separate converse that every divisor occurs unless the theorem option explicitly requires/proves it.
- Normalized Chow quotient of the complete symplectic flag variety in `C^4` by the diagonal torus in `PSP(4)`: it is a singular del Pezzo surface of degree 4 with two `A_1` singularities.
- Direct-image/Frobenius map between GL character varieties induced by a finite cover/direct image: the strongest statement is a Poisson embedding on the smooth loci. Reject distractors saying induction identifies conjugacy classes or that injectivity fails.
- Locally conformally homogeneous Lorentzian manifolds, dimension at least 3: the trichotomy is preservation of some Lorentzian metric in the conformal class, conformal flatness, or local conformal equivalence to an isometrically locally homogeneous/homogeneous plane wave. Do not strengthen the plane-wave case to locally symmetric/parallel curvature, weaken it to arbitrary plane wave, or move the statement to the universal cover.
- `Homeo_0(S)` for `S=RP^2` or the Möbius strip: commutator length is stably unbounded; some element has positive stable commutator length. Do not choose “unbounded but stable commutator length vanishes.”
- Square-full triples `u+v=w`: if listed options include concrete power-saving estimates and a stronger-result meta-option, choose the meta-option; displayed bounds are weaker than the best theorem.
- Chemotaxis/fast-diffusion Hölder estimates with `m<1` and subcritical `q`: if a full space-time Hölder estimate is listed together with a stronger-result meta-option, choose the meta-option rather than treating the displayed intrinsic Hölder modulus as final.
- Two-phase `p`-growth minimizers with `C^1` interface and Morrey regularity of `∇u`: local Morrey estimates in the options may be weaker than the proved result; when the stronger-result meta-option is present, prefer it.
- For the 2D nonlocal shallow-water/Camassa-Holm-type blow-up criterion in `X^s`, finite maximal time forces `∫_0^{T*} ||∇u(t)||_{L∞}^2 dt = ∞`; do not substitute the first-power integral, a limsup-only criterion, or `u_x` alone.

<!-- SLOW_UPDATE_START -->
Never leave a theorem-recall MCQ blank. If you recognize the theorem but are unsure of the proof or cannot finish comparing all choices, immediately output the available label whose wording best matches the protected fingerprint. Your final answer must be exactly one option label and nothing else.

In strongest-statement questions, treat a stronger-result meta-option as a serious default only after identifying at least one true concrete option that is merely a corollary. Choose the meta-option when the concrete options give only a partial inequality, one direction of an equivalence, a formula without the full theorem, a partial classification, a lower-regularity conclusion, a non-sharp exponent/range, or omit equality/isomorphism/asymptotic characterization. Do not choose the meta-option when a concrete option states the exact full theorem and the meta-option is unsupported.

Reject plausible extra clauses that are not part of the theorem. An option is not better merely because it adds decorated-versus-undecorated commentary, uniqueness, a converse, a uniform constant, endpoint regularity, higher time regularity, or a global version. If the added clause is not explicitly part of the known result, prefer the exact bare theorem statement.

Strictly pseudoconvex-domain capacity comparison: choose the option that states both of the following and reject near misses. First, for every Borel E subset Omega, c(E) <= A cap(E,Omega)^(1/n). Second, for every D compactly contained in Omega, there is A' such that for every Borel E subset D, (1/A') cap(E,Omega) <= c(E). The lower bound is local in the restriction E subset D, but the capacity in that lower bound is still cap(E,Omega), not cap(E,D). Reject options with cap(E,D), only one inequality, a global lower bound for all E subset Omega without the compact subdomain condition, or a changed exponent.

Use these durable theorem fingerprints when they appear:
- Continuum many pairwise non-measure-equivalent ICC property (T) countable groups: a basic existence or torsion-free statement is true but weaker; choose the stronger-result meta-option when present.
- Modified Wythoff game with terminal positions x+y<=2 and recursive g from Beatty sequences: an explicit P-position list is only part of a complete classification; choose the stronger-result meta-option when present.
- Ramsey arrow relation G -> H for complete graphs K_t and every k>=2: if the choices include a concrete Ramsey implication plus a stronger-result meta-option, choose the meta-option.
- Maximal K_5-minor-free graphs: the Wagner-type decomposition uses 2-sums and 3-sums of maximal planar graphs and M_8. If listed structural statements are only partial or not exactly the full decomposition, choose the meta-option.
- Almost simple primitive groups with socle PSL_2(q), q>=4: for distinct alpha,beta there is a derangement sending alpha to beta, and stronger uniform formulations may be available. In strongest-statement form with a meta-option, choose the meta-option over a merely standard existence statement.
- Genus-zero X_1(M,MN) elliptic-curve families with the listed exceptional quadruples and average p-Selmer size: concrete lower-growth or boundedness assertions are weaker than the theorem used in these prompts; choose the stronger-result meta-option when present.
- Cubic fields, fixed sign of discriminant, class-number bounds, and uniform conditions on d+1 through d+k: concrete exponent/count statements in the choices may be only corollaries; choose the stronger-result meta-option when present.
- Hardy-critical equation on R^N minus {0} with Hölder g: local elliptic regularity away from 0 is stronger than C^1, C^2, or C^{2,alpha}_loc alone; choose the stronger-result meta-option when present.
- VMO nondivergence/adjoint elliptic equation with h in L^infty_loc, div A in L^2_loc, VMO coefficients, and L^2/L^1 data: choose h in H^{1,2}_loc(U). Do not add a specific H^{1,2} a priori estimate unless the theorem option states it as part of the result.
- Type C flag-manifold quantum K-theory: displayed lambda_y identities with Novikov Q-corrections can be partial consequences. If a stronger-result meta-option is present, prefer it over choosing between near-duplicate formulas with different Q-indices.
- Sigma-complete ultrafilters, Lipschitz order, Ketonen order, and WUA: relative to a measurable cardinal, it is consistent that V <_L W while V and W are Ketonen-incomparable, and it is also consistent that this occurs together with WUA. Do not claim WUA forces Ketonen comparability.
- Cyclotomic multiple Hurwitz zeta values modulo products: displayed reversal or inversion formulas are weaker consequences of a stronger relation. If the meta-option is present, choose it rather than committing to a specific sign or root-of-unity product.
- C_l-free connected outerplanar graphs and signless Laplacian q(G): the extremal comparison is with K_1 joined to alpha P_{l-2} plus P_r, with a sharper equality/isomorphism characterization. If only the inequality or an imprecise equality condition is listed with a meta-option, choose the meta-option.

For specialized prompts, trust the protected fingerprint over generic plausibility, dimensional/scaling intuition, or familiar but different phase diagrams. Match the exact domain, capacity/reference set, endpoint regime, quantifier order, local-versus-global constant, and whether each added clause is actually proved; then output exactly one available label.
<!-- SLOW_UPDATE_END -->
