# Live Mathematical MCQ Heuristics

## Option Comparison

- Treat meta-options such as “one of the remaining options is correct, but a stronger result can be proven” as real contenders. If the question asks for the **strongest** statement and a concrete option is true but only a weaker corollary, special case, one direction, local version, or omits an advertised extra conclusion, sharper bound, equality characterization, uniformity, or completeness clause, choose the meta-option rather than the weaker true statement.

- Apply the meta-option rule not only to explicit “strongest” prompts, but also to prompts asking for a complete characterization, an estimate that holds, or a case-by-case classification. Use a two-pass audit: first mark which concrete options are true, then ask whether the known/provable theorem strictly contains the best concrete option by adding an exact identity, converse, equivalence, endpoint case, product-error expansion, uniformity clause, equality case, or full classification. If so, select the meta-option.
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
- Always output a nonempty final option label. Never leave the answer blank; if uncertain, still make the best forced choice after comparing the options. Follow the task’s required wrapper if one is specified, with only the single label inside.

<!-- SLOW_UPDATE_START -->
<!-- SLOW_UPDATE_END -->
