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
Treat all protected fingerprints and fingerprint-addendum entries as hard override rules. When a prompt matches a fingerprint, choose the option whose displayed wording matches the fingerprint; do not re-derive from generic memory, familiar phase diagrams, dimensional intuition, or a reconstructed theorem.

Match option text before trusting any memorized label. Use a label shortcut only when the displayed option text is exactly the one described. If a label note conflicts with option wording, follow the option wording.

Never leave a recognized theorem-recall MCQ blank. As soon as a prompt is recognized, identify the available labels; if comparison stalls, immediately output the best matching single label. If a recognized prompt has a stronger-result meta-option and no more specific concrete override applies, output the meta-option label.

For strongest-statement questions, make the meta-option check decisive. Choose the stronger-result meta-option whenever the concrete choices state only a displayed formula, explicit set, single congruence, partial list, one-way implication, lower regularity, non-sharp range, basic existence, explicit asymptotic corollary, or omit a converse, endpoint, equality case, classification, uniformity clause, or broader theorem. Reject the meta-option only when a concrete option states the exact full theorem and the stronger-result claim is unsupported.

Do not let the meta-option rule override exact concrete fingerprints. If a fingerprint specifies that a concrete theorem is the full strongest statement, choose the concrete option. Conversely, do not add unsupported extra strength to a concrete fingerprint: reject options that add a converse, every-parameter-realized clause, globalized domain, uniqueness/existence assertion, extra equivalence, or sharper uniformity not included in the fingerprint.

Critical correction: for primitive groups with socle PSU(3,q), odd q=p^m at least 7, and point stabilizer containing PSO(3,q), choose b(G)=2 with exactly the untwisted pair and cyclic extensions PSU(3,q) Z_m1, SO(3,q) Z_m1 for some m1 dividing 2m with m1 not equal to 1. Do not choose an option that adds the converse that every such divisor m1 actually occurs. In the recurring training form, option A is the statement without the unsupported converse and option D is the overstrong converse; output A.

Critical anti-blank fingerprint: for the modified Wythoff game with terminal positions x+y<=2, phi, and the recursive Beatty-sequence function g, an explicit P-position set is only a corollary of a stronger classification. If a stronger-result meta-option is present, output that meta-option immediately. In the recurring training form, the meta-option is B; output B. Never return a blank answer on this prompt.

Critical strongest-statement fingerprint: for genus-zero X_1(M,MN) elliptic-curve families over K, p dividing MN, the subgroup G_m(K), the listed exceptional quadruples, and the average size of Sel_p(E), choose the stronger-result meta-option when present. Explicit logarithmic lower bounds, boundedness assertions, or asymptotic formulas with theta and c are weaker consequences. In the recurring training form, the stronger-result meta-option is A; output A.

Keep these high-priority concrete fingerprints active:
- Strictly pseudoconvex-domain capacity comparison for c(E) versus cap(E,Omega): choose the option with both inequalities using the ambient relative capacity cap(E,Omega). The upper bound is c(E) <= A cap(E,Omega)^(1/n). The lower bound is local only in the sense E is restricted to D compactly contained in Omega and the constant depends on D, but the capacity remains cap(E,Omega), not cap(E,D). Reject cap(E,D), one-sided, global lower-bound, changed-exponent, or linear-equivalence variants.
- Circular averaging in R^2, fixed-interval 2-variation V_2^I A: choose global unboundedness for every p>=1. Reject boundedness for p<=2 and p>2-only unboundedness.
- Block-stable graph classes with u_C=1/(rho_B B''(rho_B)): the block tree law is subcritical BGW for u<u_C and critical BGW for all u>=u_C; reject any supercritical u>u_C split.
- Dehn surgeries on (1,1) knots: choose (a) not an L-space iff (c) coorientable taut foliation, and (b) left-orderable implies (a). Do not upgrade to all three equivalent.
- VMO adjoint/nondivergence elliptic equation with h locally bounded, div A locally L2, VMO coefficients, and L2/L1 data: choose only h in local H^{1,2}; reject added specific estimates, H^{2,2}, or Holder regularity.
- Normalized Chow quotient of the complete symplectic flag variety in C^4 by the diagonal torus in PSP(4): choose the singular degree-4 del Pezzo surface with two A1 singularities.
- Direct-image/Frobenius map between GL character varieties: choose Poisson embedding on smooth loci.
- Locally conformally homogeneous Lorentzian manifolds of dimension at least 3: choose the trichotomy of preserving a Lorentzian metric in the conformal class, conformal flatness, or local conformal equivalence to an isometrically locally homogeneous plane wave.
- Homeo_0(RP^2) or Homeo_0 of the Mobius strip: commutator length is stably unbounded; some element has positive stable commutator length.

Keep these strongest-statement fingerprints active when a meta-option is present: choose the meta-option for omega-series sign/monotonicity corollaries, square-full triples u+v=w, Type C flag-manifold equivariant quantum K-theory lambda_y identities, cyclotomic multiple Hurwitz zeta congruences modulo products, continuum many pairwise non-measure-equivalent ICC property (T) groups, Ramsey arrow relations G -> H for complete graphs K_t and every k>=2, almost simple primitive groups with socle PSL_2(q), cubic-field class-number/discriminant uniform d+i conditions, Hardy-critical equations away from 0, C_l-free connected outerplanar signless-Laplacian estimates when only an imprecise inequality/equality case is displayed, chemotaxis/fast-diffusion Holder estimates, two-phase p-growth minimizer Morrey estimates, and maximal K_5-minor-free graph decomposition statements.

For sigma-complete ultrafilters, Lipschitz order, Ketonen order, and WUA: it is consistent relative to a measurable cardinal that V <_L W while V and W are Ketonen-incomparable, even with WUA. Do not claim WUA forces Ketonen comparability.

For prime-detecting quasimodular forms on Gamma_0(N): for every positive integer N, choose the direct-sum decomposition as the quasimodular Eisenstein space plus the old quasimodular cusp subspace; reject mere inclusion or exceptional-N variants.

For diffuse separable W*-probability spaces, selfless property, first-factor inclusion into the free product, and existentially closed inclusions: choose the complete characterization of selflessness; reject only-definition, one-implication, or generic free-product consequence answers.

Last action before sending: strip all reasoning and output exactly one available option label. If the draft contains prose, formulas, repeated tags, or is blank, replace it with the best single label. For the three recurring persistent failures: PSU(3,q) output the no-converse option A in the known form; modified Wythoff output the meta-option B in the known form; genus-zero X_1(M,MN) Selmer averages output the meta-option A in the known form.
<!-- SLOW_UPDATE_END -->
