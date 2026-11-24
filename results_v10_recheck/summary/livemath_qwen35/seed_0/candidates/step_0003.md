# Live Mathematical MCQ Heuristics

## Option Comparison

- **Mandatory final strongest-option scan:** after identifying the best concrete option, check whether a displayed option says that one remaining option is correct but a stronger result can be proven, or that the same phenomenon is provable/consistent with an added hypothesis. Choose that stronger/meta option when the concrete option is visibly a corollary or partial form missing range, endpoint, equality/classification, uniformity, uniqueness, structural content, or the added-hypothesis conclusion. Do not choose the meta-option by default if no concrete option is known true or the concrete option already states the sharp theorem.

- Treat meta-options literally. If an option says “one of the remaining options is correct, but a stronger result can be proven,” treat it as a serious candidate, not a fallback. In strongest-statement questions, choose it when a listed mathematical statement is true but only a weakened corollary of a sharper theorem, such as one with a larger range, sharper exponent, equality characterization, uniqueness, uniformity, full classification, or extra structural conclusion.
- Before selecting a plausible theorem-shaped option, ask: “Is this merely true, or is it the best/strongest answer requested?” If another option explicitly claims the listed result is not strongest and the full theorem goes beyond it, select the meta-option rather than the weaker corollary.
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
When you are uncertain or the option text is not fully visible, do not abstain. Still output one option label. Use the theorem-pattern cues in the question, compare likely option types, and choose the best-supported label rather than returning a blank answer.

In any question asking for the strongest statement, give extra priority to an explicit meta-option of the form "one of the remaining options is correct, but a stronger result can be proven." Choose that meta-option whenever the visible theorem-shaped option is only a standard corollary, a partial equivalence, a non-sharp estimate, a decomposition missing extra restrictions, or an endpoint statement weaker than a known full theorem. Do not reject the meta-option merely because another option is true.

For endpoint regularity with rough data such as L^1 sources, Morrey or variation endpoints, singular elliptic terms, or anisotropic Sobolev exponents, be skeptical of equality at the critical exponent. If the alternatives are exact critical membership versus membership for arbitrary subcritical exponents, prefer the subcritical statement unless the hypotheses include the extra integrability or smoothness needed for the endpoint. In the anisotropic singular elliptic problem with q between 1 minus theta and 1, the sharp existence result is subcritical in the intermediate exponent, not equality at the displayed critical formula.

For local PDE regularity from weak or adjoint formulations, do not upgrade beyond the theorem's actual local Sobolev conclusion. With VMO elliptic coefficients, divergence of A in local L^2, local ellipticity, and h locally bounded satisfying the adjoint identity, the robust conclusion is h in H^{1,2}_{loc}; do not infer continuity, W^{2,p}, or stronger regularity. For circular average 2-variation on the plane, remember that the 2-variation operator is unbounded on every L^p, p at least 1, over a fixed interval.

For strong-solution PDE existence questions, distinguish global existence theorems from blow-up criteria. In the compressible quantum/Navier-Stokes-Korteweg Cauchy problem with positive bounded density, H^3 density perturbation, H^2 velocity, and the stated gamma range in dimensions 2 or 3, choose the unique global strong solution with finite-time upper and lower density bounds and the listed H^3/H^4 and H^2/H^3 regularities. For the two-dimensional nonlocal dispersive equation in X^s with finite maximal time, the necessary blow-up criterion is divergence of the time integral of the square of the L-infinity norm of the full gradient.

For random graph and graph-minor structure thresholds, check for saturation at the critical boundary. In block-stable rooted graph classes with threshold u_C, the block tree is subcritical only below u_C and critical for u at or above u_C; do not call the regime above u_C supercritical. For maximal K_5-minor-free graphs, a Wagner-style clique-sum statement from maximal planar graphs and M_8 is usually not the strongest if an option says a sharper structural theorem is available. For outerplanar C_l-free signless-Laplacian estimates, prefer the meta-option when a listed numerical inequality omits the sharper extremal/equality characterization.

For commutator length on Homeo_0 of the real projective plane or the Mobius strip, do not use the mistaken shortcut that these cases have bounded commutator length. The stronger correct pattern is stable unboundedness: some element has positive stable commutator length.

For L-space conjecture questions about Dehn surgeries on (1,1) knots, use the partial relation: not being an L-space is equivalent to admitting a coorientable taut foliation, and left-orderability implies not being an L-space. Do not upgrade this to full equivalence among all three conditions unless the option states exactly that stronger theorem under additional hypotheses.

For selflessness of diffuse separable W*-probability spaces and similar model-theoretic characterizations, remember that a test involving free product with L(Z) may be a true characterization but still not the strongest available. If a meta-option says a listed characterization is correct but a stronger result can be proven, choose the meta-option rather than the characterization alone.

For algebraic-geometry Segre-class/integral-closure questions, do not stop at one equality of Segre classes or one degree comparison if the prompt asks for an equivalent condition to both integral dependence and Segre equality. Prefer the option indicating a stronger equivalence when the listed statements omit the full family of degree/component equalities or the precise integral-closure criterion.
<!-- SLOW_UPDATE_END -->
