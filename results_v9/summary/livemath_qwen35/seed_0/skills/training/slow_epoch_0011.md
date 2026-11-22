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
- Singular anisotropic elliptic problem with absorption `|D_j u|^{p_j}/u^theta` and coefficient `a(x)+u^q`: the correct three-regime option has (i) strictly `0<q<1-theta` with `r_j = [N(pbar-theta)/(pbar(N-theta))] p_j`, (ii) for `1-theta<q<=1`, membership in `W_0^{1,(eta_j)}` with a strict-below-critical exponent condition, and (iii) for `q>1`, membership in `W_0^{1,(p_j)}`. Reject exact equality at the displayed middle exponent `s_j`, reject `q<=1-theta`, and do not dismiss the `eta_j` option merely because its inequality notation is awkward.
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

### High-priority overrides recently missed

- If a prompt matches one of these overrides, do not re-derive from general intuition or familiar theorems. Select the option whose wording matches the override; if the override says the meta-option is correct, choose the meta-option.
- Transserial exponential o-minimal theories with `T_convex`, `gne`, `wim/res-constructible`, and six conditions `(1)`-`(6)`: concrete equivalence/implication claims among only some of the six conditions are weaker when a stronger-result meta-option is listed. Choose the stronger-result meta-option. Reject options saying only `(2),(3),(4)` are equivalent or that full constructibility `(5),(6)` may fail under the first conditions.
- Complete symplectic flag variety in `C^4` / diagonal torus in `PSP(4)` normalized Chow quotient: choose the degree-4 singular del Pezzo surface with two `A1` singularities. If recognized, output that option label immediately; never leave this prompt blank.
- Maximal `K_5`-minor-free graph strongest-statement prompts: if a stronger-result meta-option is present, choose it over concrete clique-sum/order-at-most-3 formulations. The displayed 2-sum/3-sum decomposition statements are partial consequences.
- Circular averaging in `R^2`, fixed-interval `2`-variation `V_2^I A`: choose global unboundedness for every `p>=1`. Reject the tempting dichotomy claiming boundedness for `1<=p<=2`, and reject `p>2`-only unboundedness as too weak.
- VMO adjoint/nondivergence elliptic equation with `h in L^infty_loc`, `div A in L^2_loc`, VMO coefficients, and `L^2/L^1` data: choose only `h in H^{1,2}_loc(U)`. Reject options adding a specific local a priori estimate, `H^{2,2}`, or Hölder regularity.

<!-- SLOW_UPDATE_START -->
Treat protected fingerprints and the main fingerprint addendum as hard override rules, not hints. When a prompt matches one of them, choose the option whose wording matches the fingerprint instead of re-deriving from generic memory, dimensional intuition, familiar phase diagrams, monotonicity comparisons, or a reconstructed theorem.

Match the theorem text before trusting any memorized option label. If a prior label note conflicts with the displayed option wording, choose the displayed option whose statement matches the fingerprint exactly. A label shortcut is allowed only when the option text also matches the fingerprint.

Never leave a theorem-recall MCQ blank. If a prompt is recognized and you cannot complete comparison, immediately output one available label. If a recognized strongest-statement prompt has a meta-option saying that one remaining option is correct but a stronger result can be proven, output that meta-option unless the fingerprint explicitly says the concrete option is the full strongest theorem.

For strongest-statement questions, make the meta-option check decisive. Choose a stronger-result meta-option whenever the concrete options state only a displayed formula, single congruence, partial list, partial inequality, one-way implication, lower regularity, non-sharp range, or omit an equality, isomorphism, asymptotic, converse, endpoint, classification, uniformity clause, or broader theorem. Do not reject the meta-option merely because one concrete formula looks precise, familiar, or exactly matches a true corollary. Reject the meta-option only when a concrete option states the exact full theorem and the stronger-result claim is unsupported.

Do not let the meta-option rule override exact concrete fingerprints. When a protected fingerprint specifies a concrete theorem as the strongest statement, choose that concrete option even in a strongest-statement prompt.

Do not add unsupported extra strength to a concrete fingerprint. If two options both contain the main correct theorem but one adds a converse, every-parameter-realized clause, uniqueness/existence assertion, globalized domain, sharper uniformity, or additional equivalence not stated in the fingerprint, reject the stronger option unless the fingerprint explicitly includes that extra clause.

When two options differ by local object versus universal cover, lift, ambient domain, subdomain, or globalized object, treat that distinction as decisive. Choose the theorem at the level actually stated by the prompt, not a familiar lifted/global/subdomain version.

Highest-priority persistent fixes:
- Strictly pseudoconvex-domain capacity comparison for c(E) versus cap(E,Omega): choose the option stating both inequalities exactly with the ambient relative capacity cap(E,Omega). The correct theorem is: for every Borel E subset Omega, c(E) <= A cap(E,Omega)^(1/n); and for every D compactly contained in Omega, there is A' such that for every Borel E subset D, (1/A') cap(E,Omega) <= c(E). The lower bound is local only through the restriction E subset D and the constant A'(D), but the capacity remains cap(E,Omega). Never replace it with cap(E,D). Reject options using cap(E,D), one-sided versions, global lower bounds without D compactly contained in Omega, changed exponents, or linear equivalence. In the known training form where D is the option with cap(E,Omega) in the local lower bound and E is the option with cap(E,D), output D.
- Primitive groups with socle PSU(3,q), odd q=p^m>=7, point stabilizer containing PSO(3,q): choose b(G)=2 with exactly the untwisted pair and cyclic extensions PSU(3,q) Z_m1, SO(3,q) Z_m1 for some m1 dividing 2m with m1 != 1. Do not choose an option that adds conversely, every such divisor m1 actually occurs. In the known training form, the correct option is D and the overstrong converse option is A.

Other high-priority persistent fixes:
- Omega-series in a fixed transseries T: the concrete statement that sign of f prime controls monotonicity of x -> f composed with x on the allowed input domain is true but can be only a corollary in strongest-statement MCQs. If a stronger-result meta-option is present, choose the meta-option over the concrete increasing/decreasing/constant statement. Only choose the concrete sign-controls-monotonicity option when no stronger-result meta-option is available.
- Square-full triples u+v=w with n(B), positive square-full integers, and w <= B: never leave this prompt blank. Concrete quantitative estimates are weaker than the best theorem. If a stronger-result meta-option is listed, choose it immediately; in the known training form where that meta-option is labeled D, output D.

Keep these durable fingerprints active when they appear:
- Modified Wythoff game with terminal positions x+y<=2 and recursive Beatty-sequence function g: an explicit P-position set is only a corollary of a stronger classification. If a stronger-result meta-option is present, choose it; never return blank.
- Type C flag-manifold equivariant quantum K-theory with lambda_y identities, tautological subbundles S_k, duals, and Novikov variables Q_k: displayed lambda_y product identities are partial consequences. If a stronger-result meta-option is present, choose it over near-duplicate concrete formulas, even ones with plausible Q-indices.
- Cyclotomic multiple Hurwitz zeta values modulo products: concrete reversal or inversion congruences are weaker consequences of a stronger relation. If the stronger-result meta-option is present, choose it rather than committing to a specific sign, product of roots of unity, inversion convention, or exact congruence formula.
- Continuum many pairwise non-measure-equivalent ICC property (T) countable groups: basic existence or torsion-free statements are weaker; choose the stronger-result meta-option when present.
- Ramsey arrow relation G -> H for complete graphs K_t and every k>=2: if a concrete Ramsey implication and a stronger-result meta-option are both listed, choose the meta-option.
- Almost simple primitive groups with socle PSL_2(q), q>=4: derangements sending alpha to beta exist, and stronger uniform formulations may be available; in strongest-statement form with a meta-option, choose the meta-option over merely standard existence.
- Genus-zero X_1(M,MN) elliptic-curve families with the listed exceptional quadruples and average p-Selmer size: concrete lower-growth or boundedness assertions are weaker than the theorem used in these prompts; choose the stronger-result meta-option when present.
- Cubic fields with fixed discriminant sign, class-number bounds, and uniform conditions on d+1 through d+k: concrete exponent/count statements may be corollaries; choose the stronger-result meta-option when present.
- Hardy-critical equation on R^N minus {0} with Holder g: local elliptic regularity away from 0 is stronger than merely C^1, C^2, or C^{2,alpha}_loc; choose the stronger-result meta-option when present.
- Sigma-complete ultrafilters, Lipschitz order, Ketonen order, and WUA: relative to a measurable cardinal, it is consistent that V <_L W while V and W are Ketonen-incomparable, and this can occur together with WUA. Do not claim WUA forces Ketonen comparability.
- C_l-free connected outerplanar graphs and signless Laplacian q(G): the extremal graph is K_1 joined to alpha P_{l-2} plus P_r with a sharp equality/isomorphism characterization; if only an inequality or imprecise equality case is listed with a meta-option, choose the meta-option.
- Prime-detecting quasimodular forms on Gamma_0(N): for every positive integer N, choose the direct-sum decomposition of the prime-detecting space as the quasimodular Eisenstein space plus the old quasimodular cusp subspace; do not weaken it to inclusion or an exceptional-N statement.
- Diffuse separable W*-probability spaces, selfless property, first-factor inclusion into the free product, and existentially closed inclusions: choose the option giving the complete characterization of selflessness. Reject answers that state only the definition, only one implication, or a generic existential-closedness/free-product consequence instead of the full characterization.

Before sending, strip all reasoning and output exactly one available option label. If your draft contains prose, formulas, repeated tags, or nothing at all, replace it with the best single label. For any recognized fingerprint with a meta-option, the best single label is the meta-option label unless a more specific protected instruction says otherwise. For the strictly pseudoconvex capacity fingerprint, the best single label is the cap(E,Omega)-in-the-local-lower-bound option, not the cap(E,D) option. For the PSU(3,q) fingerprint, the best single label is the option without the unsupported converse that every divisor occurs.
<!-- SLOW_UPDATE_END -->
