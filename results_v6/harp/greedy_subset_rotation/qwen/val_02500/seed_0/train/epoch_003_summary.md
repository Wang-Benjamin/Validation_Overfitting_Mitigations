# Training error table

- Training answers: 1000 (546 correct, 454 wrong; accuracy 54.6%)
- Answers without \boxed{}: 1.7%
- Probably truncated (no \boxed{} and at least 10000 characters): 0.0%
- Wrong answers without a valid tag: 1

## Errors by type

| error type | count | share of errors | targeted |
|---|---|---|---|
| wrong_method | 289 | 63.7% | yes |
| arithmetic_slip | 96 | 21.1% | yes |
| misread_question | 35 | 7.7% | yes |
| counting_over_or_under | 24 | 5.3% | yes |
| answer_form_or_unboxed | 8 | 1.8% | yes |
| other | 1 | 0.2% | no |
| truncated | 1 | 0.2% | yes |

## Example causes

- wrong_method (harp/1973/AHSME/27): The model incorrectly derived the relationship between $x$ and $y$ by equating $\frac{1}{x} = \frac{y}{uv}$, whereas the correct relationship is $x \leq y$.
- wrong_method (harp/2023/AMC_12B/23): The answer incorrectly assumes that the number of distinct products increases in a way that reaches 936 at n = 6, but the correct approach involves analyzing the prime factorization and counting the number of distinct triplets (h, i, j) that can be formed, which leads to n = 11.
- wrong_method (harp/2006/AMC_12B/15): The answer incorrectly assumes the hexagon is composed of trapezoids and triangles with bases 2 and 4 and height 6, while the correct solution involves using geometric properties of tangents and calculating areas based on right triangles and rectangles formed by the tangents and radii.
- arithmetic_slip (harp/1973/AHSME/9): The calculation of the area of $\triangle CHM$ using the determinant formula results in $\frac{1}{8}$, but the correct value should be $K$ which leads to the correct final answer of $4K$.
- arithmetic_slip (harp/2022/AIME_I/13): The calculation of Euler's totient function for 9999 results in 6000, but the correct number of distinct numerators is 392, indicating an error in the arithmetic or application of the totient function.
- arithmetic_slip (harp/2003/AMC_10A/20): The model incorrectly calculates the number of integers between 121 and 728 as 608, when the correct count is 608 (728 - 121 + 1 = 608), but the reference solution correctly approximates 608/900 as 0.7 instead of 0.6756.
- misread_question (harp/1968/AHSME/10): The answer concludes that not all students are honest, but the correct conclusion is that some students are not fraternity members based on the given premises.
- misread_question (harp/2017/AIME_I/5): The model incorrectly assumed that the digits $a, b, c, d$ must be between 1 and 7, but the problem specifies that the number in base eight is $\underline{ab} . \underline{cd}$, where all digits are nonzero, and the number in base twelve is $\underline{bb} . \underline{ba}$, which implies that $b$ can be up to 11 in base twelve, but $a, c, d$ must be valid in base eight (so 1-7).
- misread_question (harp/1968/AHSME/14): The model answer solves for $ y $ but the question asks for $ x $, which is the same as $ y $ due to the symmetry of the equations, but the final answer should be $ x $ as per the question.
- counting_over_or_under (harp/1995/AJHSME/25): The model counted 11 buses, but the correct count is 10, likely due to an error in including or excluding a specific bus in the time frame.
- counting_over_or_under (harp/2017/AMC_10A/23): The model incorrectly counts some collinear points, leading to an overcount of degenerate triangles and thus an incorrect final answer.
- counting_over_or_under (harp/1999/AIME/3): The model answer only finds $ n = 9 $ and $ n = 10 $, but the correct solution includes $ n = 1 $ and $ n = 18 $, leading to an incorrect sum of 19 instead of 38.
- answer_form_or_unboxed (harp/2006/AMC_10A/11): The final answer is provided in a formatted text box instead of being boxed as requested.
- answer_form_or_unboxed (harp/1962/AHSME/28): The final answer is correctly boxed but the problem specifies the answer should be "10 or 100, only" rather than a set notation.
- answer_form_or_unboxed (harp/2012/AMC_10B/12): The final answer is missing from \boxed{} and is presented as text instead of being boxed as required.
- truncated (harp/2009/AMC_12B/11): The answer stops before reaching a final answer, for example because it runs too long.

## Accuracy and errors by level and subject

| category | answers | accuracy | errors by type |
|---|---|---|---|
| level_1/algebra | 6 | 66.7% | wrong_method 1, arithmetic_slip 1 |
| level_1/counting_and_probability | 24 | 62.5% | wrong_method 9 |
| level_1/geometry | 30 | 53.3% | wrong_method 10, misread_question 1, counting_over_or_under 3 |
| level_1/number_theory | 21 | 71.4% | wrong_method 3, arithmetic_slip 1, misread_question 2 |
| level_1/prealgebra | 89 | 73.0% | wrong_method 10, arithmetic_slip 7, misread_question 4, counting_over_or_under 2, answer_form_or_unboxed 1 |
| level_2/algebra | 71 | 76.1% | wrong_method 9, misread_question 4, counting_over_or_under 1, answer_form_or_unboxed 3 |
| level_2/counting_and_probability | 46 | 69.6% | wrong_method 10, arithmetic_slip 1, misread_question 1, counting_over_or_under 2 |
| level_2/geometry | 81 | 65.4% | wrong_method 22, arithmetic_slip 5, answer_form_or_unboxed 1 |
| level_2/number_theory | 34 | 61.8% | wrong_method 5, arithmetic_slip 5, misread_question 2, answer_form_or_unboxed 1 |
| level_2/prealgebra | 79 | 73.4% | wrong_method 8, arithmetic_slip 7, misread_question 5, counting_over_or_under 1 |
| level_2/precalculus | 3 | 33.3% | wrong_method 2 |
| level_3/algebra | 94 | 68.1% | wrong_method 16, arithmetic_slip 5, misread_question 5, counting_over_or_under 2, answer_form_or_unboxed 1, truncated 1 |
| level_3/counting_and_probability | 47 | 44.7% | wrong_method 17, arithmetic_slip 4, counting_over_or_under 5 |
| level_3/geometry | 82 | 40.2% | wrong_method 36, arithmetic_slip 12, misread_question 1 |
| level_3/number_theory | 29 | 48.3% | wrong_method 7, arithmetic_slip 6, misread_question 1, counting_over_or_under 1 |
| level_3/prealgebra | 10 | 60.0% | arithmetic_slip 3, misread_question 1 |
| level_3/precalculus | 23 | 56.5% | wrong_method 5, arithmetic_slip 2, misread_question 1, counting_over_or_under 1, answer_form_or_unboxed 1 |
| level_4/algebra | 45 | 40.0% | wrong_method 16, arithmetic_slip 9, misread_question 1, other 1 |
| level_4/counting_and_probability | 29 | 37.9% | wrong_method 12, arithmetic_slip 5, counting_over_or_under 1 |
| level_4/geometry | 40 | 32.5% | wrong_method 20, arithmetic_slip 5, misread_question 2 |
| level_4/number_theory | 15 | 26.7% | wrong_method 6, arithmetic_slip 2, misread_question 2, counting_over_or_under 1 |
| level_4/precalculus | 11 | 36.4% | wrong_method 6, arithmetic_slip 1 |
| level_5/algebra | 12 | 8.3% | wrong_method 9, arithmetic_slip 2 |
| level_5/counting_and_probability | 10 | 10.0% | wrong_method 7, arithmetic_slip 1, counting_over_or_under 1 |
| level_5/geometry | 12 | 8.3% | wrong_method 7, arithmetic_slip 4 |
| level_5/number_theory | 3 | 0.0% | wrong_method 2, counting_over_or_under 1 |
| level_5/precalculus | 6 | 33.3% | wrong_method 3, arithmetic_slip 1 |
| level_6/algebra | 7 | 28.6% | wrong_method 5 |
| level_6/counting_and_probability | 11 | 9.1% | wrong_method 9, counting_over_or_under 1 |
| level_6/geometry | 15 | 6.7% | wrong_method 11, arithmetic_slip 3 |
| level_6/number_theory | 8 | 0.0% | wrong_method 4, arithmetic_slip 2, misread_question 2 |
| level_6/precalculus | 7 | 28.6% | wrong_method 2, arithmetic_slip 2, counting_over_or_under 1 |
