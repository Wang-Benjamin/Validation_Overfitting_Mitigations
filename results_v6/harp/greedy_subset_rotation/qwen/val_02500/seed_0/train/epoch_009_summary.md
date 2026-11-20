# Training error table

- Training answers: 1000 (547 correct, 453 wrong; accuracy 54.7%)
- Answers without \boxed{}: 1.9%
- Probably truncated (no \boxed{} and at least 10000 characters): 0.4%
- Wrong answers without a valid tag: 0

## Errors by type

| error type | count | share of errors | targeted |
|---|---|---|---|
| wrong_method | 267 | 58.9% | yes |
| arithmetic_slip | 106 | 23.4% | yes |
| counting_over_or_under | 30 | 6.6% | yes |
| misread_question | 28 | 6.2% | yes |
| answer_form_or_unboxed | 15 | 3.3% | yes |
| truncated | 5 | 1.1% | yes |
| other | 2 | 0.4% | no |

## Example causes

- wrong_method (harp/2007/AMC_10B/21): The model incorrectly assumes the coordinates of points and the geometry of the square, leading to an incorrect equation that does not properly reflect the relationship between the square and the triangle.
- wrong_method (harp/2009/AMC_12B/20): The model incorrectly assumes that each plane adds an equal number of edges based on the number of vertices, while the reference solution correctly calculates the number of edges using the relationship between vertices and edges in a polyhedron.
- wrong_method (harp/2020/AMC_8/7): The model incorrectly assumes that all combinations of three digits from 3-9 can be used, but it fails to account for the constraint that the number must be between 2020 and 2400, specifically that the hundreds digit must be 0, 1, 2, or 3, and the number must not exceed 2400.
- arithmetic_slip (harp/1965/AHSME/23): The calculation of 0.01 multiplied by 4.02 is incorrectly done as 0.0402 instead of the correct value 0.0401.
- arithmetic_slip (harp/2004/AMC_12A/22): The vertical distance from the plane to the center of the larger sphere was incorrectly calculated as $\frac{\sqrt{69}}{3}$, but the correct value should be $\frac{\sqrt{69}}{3} + 1$ to account for the radius of the smaller spheres.
- arithmetic_slip (harp/1971/AHSME/4): The calculation of the principal $ P $ was incorrectly approximated as $253.00$ instead of the correct value $253.21$.
- counting_over_or_under (harp/2021/AIME_II/9): The model incorrectly counts the number of valid pairs as 120, while the correct count is 295.
- counting_over_or_under (harp/1965/AHSME/31): The model only considers $x = b$ as a valid solution but misses $x = \frac{1}{b}$ as another valid solution.
- counting_over_or_under (harp/2014/AMC_12B/20): The model incorrectly counts the number of integers in the interval (40, 60) excluding 50 as 19, when the correct count is 18.
- misread_question (harp/1976/AHSME/11): The model incorrectly identified statement I as $ Q \rightarrow P $, but it should be the contrapositive of the original statement, making it logically equivalent.
- misread_question (harp/1991/AJHSME/5): The answer assumes the checkerboards have an equal number of black and white squares, but the question is about a specific board size, not the color distribution.
- misread_question (harp/1993/AHSME/29): The answer assumes the question is asking for a set of diagonal lengths that cannot satisfy the triangle inequality, but the actual question is asking which set of lengths could NOT be the lengths of the external diagonals of a right regular prism.
- answer_form_or_unboxed (harp/1974/AHSME/6): The model concluded that the operation is commutative and associative but chose option (E) instead of (D), which is the correct choice.
- answer_form_or_unboxed (harp/1991/AHSME/8): The model provided a numerical approximation of the radius instead of the exact expression in terms of π.
- answer_form_or_unboxed (harp/1971/AHSME/23): The final answer is given as a fraction $\frac{11}{5}$, but the correct answer should be expressed as odds "11 to 5".
- truncated (harp/1973/AHSME/3): The answer stops before reaching a final answer, for example because it runs too long.
- truncated (harp/2006/AIME_II/15): The answer stops before reaching a final answer, for example because it runs too long.
- truncated (harp/1971/AHSME/16): The answer stops before reaching a final answer, for example because it runs too long.
- other (harp/2012/AMC_8/6): The answer is correct but the formatting of the final answer is slightly different from the reference solution.
- other (harp/2012/AMC_8/14): The answer is correct but the model's explanation is overly detailed and does not clearly indicate the error, though no error exists in the answer itself.

## Accuracy and errors by level and subject

| category | answers | accuracy | errors by type |
|---|---|---|---|
| level_1/algebra | 7 | 85.7% | arithmetic_slip 1 |
| level_1/counting_and_probability | 24 | 54.2% | wrong_method 5, counting_over_or_under 4, misread_question 1, other 1 |
| level_1/geometry | 21 | 66.7% | wrong_method 4, arithmetic_slip 1, misread_question 1, other 1 |
| level_1/number_theory | 20 | 55.0% | wrong_method 4, arithmetic_slip 3, misread_question 2 |
| level_1/prealgebra | 94 | 79.8% | wrong_method 6, arithmetic_slip 4, counting_over_or_under 2, misread_question 3, answer_form_or_unboxed 4 |
| level_2/algebra | 66 | 77.3% | wrong_method 7, arithmetic_slip 2, counting_over_or_under 1, misread_question 2, answer_form_or_unboxed 3 |
| level_2/counting_and_probability | 36 | 58.3% | wrong_method 12, counting_over_or_under 2, misread_question 1 |
| level_2/geometry | 78 | 55.1% | wrong_method 22, arithmetic_slip 7, counting_over_or_under 1, misread_question 3, answer_form_or_unboxed 2 |
| level_2/number_theory | 29 | 72.4% | wrong_method 4, arithmetic_slip 2, counting_over_or_under 1, truncated 1 |
| level_2/prealgebra | 81 | 76.5% | wrong_method 7, arithmetic_slip 7, misread_question 1, answer_form_or_unboxed 3, truncated 1 |
| level_2/precalculus | 6 | 66.7% | wrong_method 1, arithmetic_slip 1 |
| level_3/algebra | 94 | 62.8% | wrong_method 19, arithmetic_slip 11, counting_over_or_under 1, misread_question 4 |
| level_3/calculus | 1 | 100.0% |  |
| level_3/counting_and_probability | 51 | 35.3% | wrong_method 19, arithmetic_slip 5, counting_over_or_under 7, misread_question 1, answer_form_or_unboxed 1 |
| level_3/geometry | 72 | 59.7% | wrong_method 20, arithmetic_slip 7, misread_question 2 |
| level_3/number_theory | 37 | 48.6% | wrong_method 12, arithmetic_slip 2, counting_over_or_under 2, answer_form_or_unboxed 1, truncated 2 |
| level_3/prealgebra | 20 | 50.0% | wrong_method 4, arithmetic_slip 4, counting_over_or_under 1, answer_form_or_unboxed 1 |
| level_3/precalculus | 20 | 60.0% | wrong_method 4, arithmetic_slip 3, misread_question 1 |
| level_4/algebra | 41 | 48.8% | wrong_method 13, arithmetic_slip 7, counting_over_or_under 1 |
| level_4/counting_and_probability | 35 | 25.7% | wrong_method 17, arithmetic_slip 5, counting_over_or_under 3, misread_question 1 |
| level_4/geometry | 37 | 24.3% | wrong_method 17, arithmetic_slip 7, counting_over_or_under 1, misread_question 3 |
| level_4/number_theory | 19 | 36.8% | wrong_method 7, arithmetic_slip 2, counting_over_or_under 2, misread_question 1 |
| level_4/prealgebra | 1 | 100.0% |  |
| level_4/precalculus | 21 | 23.8% | wrong_method 13, arithmetic_slip 2, misread_question 1 |
| level_5/algebra | 6 | 0.0% | wrong_method 4, arithmetic_slip 2 |
| level_5/counting_and_probability | 11 | 18.2% | wrong_method 8, arithmetic_slip 1 |
| level_5/geometry | 14 | 21.4% | wrong_method 5, arithmetic_slip 6 |
| level_5/number_theory | 7 | 0.0% | wrong_method 6, arithmetic_slip 1 |
| level_5/precalculus | 6 | 16.7% | wrong_method 2, arithmetic_slip 2, counting_over_or_under 1 |
| level_6/algebra | 9 | 33.3% | wrong_method 4, arithmetic_slip 2 |
| level_6/counting_and_probability | 6 | 0.0% | wrong_method 6 |
| level_6/geometry | 20 | 15.0% | wrong_method 9, arithmetic_slip 7, truncated 1 |
| level_6/number_theory | 6 | 33.3% | wrong_method 3, arithmetic_slip 1 |
| level_6/precalculus | 4 | 0.0% | wrong_method 3, arithmetic_slip 1 |
