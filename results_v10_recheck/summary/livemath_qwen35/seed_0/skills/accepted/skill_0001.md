# Live Mathematical MCQ Heuristics

## Option Comparison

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
- Output the final answer as the single option label only.
- Never leave the answer blank. Even if uncertain, compare all options by logical strength and hypotheses, choose the best-supported label, and output only that label with no prose or copied option text.

<!-- SLOW_UPDATE_START -->
<!-- SLOW_UPDATE_END -->
