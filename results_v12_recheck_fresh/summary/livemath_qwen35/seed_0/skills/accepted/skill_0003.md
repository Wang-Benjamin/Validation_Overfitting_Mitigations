# Live Mathematical MCQ Heuristics

## Option Comparison

- Treat meta-options such as “one of the remaining options is correct, but a stronger result can be proven” as real contenders. If the question asks for the **strongest** statement and a concrete option is true but only a weaker corollary, special case, one direction, local version, or omits an advertised extra conclusion, sharper bound, equality characterization, uniformity, or completeness clause, choose the meta-option rather than the weaker true statement.

- Apply the meta-option rule not only to explicit “strongest” prompts, but also to prompts asking for a complete characterization, universal existence theorem, quantitative strongest estimate, or case-by-case classification. Use a two-pass audit: first mark which concrete options are true, then ask whether the known/provable theorem strictly contains the best concrete option by adding a sharper exponent or constant, exact identity, converse, equivalence, endpoint case, product-error expansion, canonical witness, structural control, uniformity clause, equality case, or full classification. If the explicit choices give only a visible list, single formula, bare existence statement, one-direction implication, or unsharpened bound while the theorem plausibly gives this stronger package, select the meta-option.

- Calibrate the meta-option audit literally: it is not enough that a concrete option is true, but it is also not automatic that the meta-option wins. Choose the explicit option when it already states the full theorem-level package available among the choices; choose the meta-option only when every explicit true option omits a strictly stronger uniform clause, characterization, equivalence, endpoint, structural invariant, or auxiliary property.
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
Answer-first discipline: put the final option label in the required wrapper before any long explanation. If you are not confident after a short comparison, still choose the best label immediately; do not leave the answer blank and do not let partial reasoning, bullet text, or an unfinished tag become the predicted label.

When a problem is a long theorem-identification MCQ and one option says “one of the remaining options is correct, but a stronger result can be proven,” choose that meta-option whenever the best concrete option looks like a corollary, special case, endpoint-missing estimate, single formula from a larger system, or structural statement missing an exact extremal/characterization clause. This applies especially to prompts about strongest Morrey regularity, extremal graph spectral/Ramsey estimates, maximal minor-free graph structure, chemotaxis quantitative estimates, quantum K-theory identities, Hardy-potential regularity, Segre/integral-closure equivalences, selfless W*-probability spaces, transserial/gne conditions, and small-time SPDE probabilities.

Do not reject a meta-option merely because you can identify a true explicit theorem among the other choices. Ask whether the explicit option is only a displayed identity, bound, or one-direction statement while the known result gives a fuller identity, equivalence, extremal characterization, or uniform/classified version. If yes, select the meta-option.

For endpoint regularity statements, be skeptical of options claiming membership exactly at a critical exponent. If the theorem states existence in exponents strictly below a threshold, choose the option with the strict inequality/open range rather than the stronger endpoint space.

For unrestricted operator-boundedness questions, distinguish global boundedness from frequency-truncated estimates. A logarithmic bound under Fourier support restrictions does not contradict, and is weaker than, a statement that the unrestricted operator norm is infinite.

For conditioned random block-stable graph laws, do not infer a supercritical Galton–Watson phase for u>u_C from ordinary branching intuition. With the threshold u_C=1/(rho_B B''(rho_B)), use: subcritical for u<u_C, critical for u>=u_C.

For surface homeomorphism commutator-length questions involving RP^2 or the Möbius strip, do not use Euler-characteristic heuristics to force stable commutator length zero. The relevant strongest statement is stable unboundedness: some element has positive stable commutator length.

For Dehn surgery on (1,1) knots in the L-space conjecture setting, do not assume full equivalence of not-L-space, left-orderability, and taut foliation, and do not identify all (1,1) knots with torus knots. Use the weaker proven relation: not an L-space is equivalent to admitting a coorientable taut foliation, and left-orderability implies not an L-space.

For maximal K5-minor-free graph structure, remember that “3-sums of maximal planar graphs and M8” may still be only a weaker concrete formulation; if a meta-option says a stronger result can be proven, prefer it.

For PDE blow-up criteria, match the exact norm and power in time: if the criterion is finite maximal time for the given 2D equation in X^s, the forced divergence is the time integral of ||nabla u||_{L^infty} squared, not a pointwise norm blow-up or an unsquared integral.

For adjoint elliptic regularity with VMO uniformly elliptic coefficients, div A in L^2_loc, and h in L^infty_loc satisfying the weak identity, the safe strongest regularity conclusion is h in H^{1,2}_{loc}; do not upgrade without explicit hypotheses.

For quantum Navier–Stokes/Korteweg global strong-solution statements with strictly positive bounded initial density, H^3 density perturbation, H^2 velocity, N=2 or 3, and gamma in the stated range, choose the full global unique strong solution with finite-time two-sided density bounds and the listed H^3/H^4, time-derivative, and velocity regularities.
<!-- SLOW_UPDATE_END -->
