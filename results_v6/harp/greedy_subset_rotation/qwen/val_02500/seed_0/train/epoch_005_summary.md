# Training error table

- Training answers: 1000 (550 correct, 450 wrong; accuracy 55.0%)
- Answers without \boxed{}: 1.4%
- Probably truncated (no \boxed{} and at least 10000 characters): 0.0%
- Wrong answers without a valid tag: 1

## Errors by type

| error type | count | share of errors | targeted |
|---|---|---|---|
| wrong_method | 273 | 60.7% | yes |
| arithmetic_slip | 99 | 22.0% | yes |
| counting_over_or_under | 37 | 8.2% | yes |
| misread_question | 31 | 6.9% | yes |
| answer_form_or_unboxed | 7 | 1.6% | yes |
| truncated | 2 | 0.4% | yes |
| other | 1 | 0.2% | no |

## Example causes

- wrong_method (harp/1993/AHSME/18): The model incorrectly assumes that both Al and Barb have rest-days on the same day once every 20 days, but the reference solution shows that they actually coincide twice in each 20-day cycle.
- wrong_method (harp/1966/AHSME/37): The model incorrectly assumes the combined work rate of all three together is $\frac{1}{t}$ when solving for $t$, but the correct approach involves setting up and solving equations based on the given time relationships.
- wrong_method (harp/1993/AIME/13): The model incorrectly assumes the positions of Jenny and Kenny and the equation of the line of sight, leading to an incorrect calculation of the tangent condition.
- arithmetic_slip (harp/2020/AMC_12A/18): The shoelace formula was applied incorrectly, leading to an incorrect area calculation.
- arithmetic_slip (harp/1992/AJHSME/24): The model incorrectly approximates $9\pi$ as 28.26, which leads to an incorrect final answer of 7.74 instead of the correct approximation of 7.7.
- arithmetic_slip (harp/2019/AIME_I/1): The model incorrectly calculates the sum of the digits as 2862 + 21 = 2883, whereas the correct sum is 342.
- counting_over_or_under (harp/2002/AMC_10A/22): The model incorrectly counts the number of operations by one, stopping at 19 when the correct answer is 18.
- counting_over_or_under (harp/1994/AIME/7): The model counts only lines passing through exactly one lattice point, but the correct solution considers all lines that pass through at least one lattice point, including those that pass through multiple points, leading to an undercount.
- counting_over_or_under (harp/2018/AMC_12A/10): The model only found two valid ordered pairs, but the correct answer is three, indicating a case or solution was missed.
- misread_question (harp/1974/AHSME/19): The model assumed the side length of the equilateral triangle is 1 inch based on approximate coordinates, but the correct approach uses the Pythagorean Theorem with the given square side length and solves for the exact side length of the equilateral triangle.
- misread_question (harp/1985/AIME/6): The model assumes arbitrary area values for the given triangles (1, 2, 3, 4) but the question provides specific numerical values that must be used to solve the problem.
- misread_question (harp/2021/AMC_10B/8): The answer incorrectly identifies the numbers in the second row from the top as 2 through 16, while the reference solution shows that the numbers in the second row are not consecutive and the correct values are D and E, which are 210 and 157 respectively.
- answer_form_or_unboxed (harp/2012/AMC_10A/2): The final answer is presented as two separate boxed values instead of a single combined answer in the required format.
- answer_form_or_unboxed (harp/1962/AHSME/28): The final answer is correctly boxed but the formatting is inconsistent with the required format, using curly braces instead of the specified format for the answer.
- answer_form_or_unboxed (harp/1975/AHSME/12): The final answer is provided as $a^3 - b^3 = 19x^3$, which is the original equation, rather than the correct conclusion that $a=3x$ or $a = -2x$.
- truncated (harp/2014/AIME_II/15): The answer stops before reaching a final answer, for example because it runs too long.
- truncated (harp/2007/AIME_II/14): The answer stops before reaching a final answer, for example because it runs too long.

## Accuracy and errors by level and subject

| category | answers | accuracy | errors by type |
|---|---|---|---|
| level_1/algebra | 5 | 80.0% | wrong_method 1 |
| level_1/counting_and_probability | 26 | 61.5% | wrong_method 6, arithmetic_slip 2, counting_over_or_under 2 |
| level_1/geometry | 31 | 67.7% | wrong_method 7, arithmetic_slip 1, counting_over_or_under 1, misread_question 1 |
| level_1/number_theory | 22 | 68.2% | wrong_method 2, arithmetic_slip 2, misread_question 3 |
| level_1/prealgebra | 80 | 76.2% | wrong_method 11, arithmetic_slip 6, misread_question 1, answer_form_or_unboxed 1 |
| level_2/algebra | 70 | 68.6% | wrong_method 11, arithmetic_slip 2, counting_over_or_under 1, misread_question 5, answer_form_or_unboxed 3 |
| level_2/counting_and_probability | 47 | 57.4% | wrong_method 16, arithmetic_slip 1, counting_over_or_under 3 |
| level_2/geometry | 75 | 46.7% | wrong_method 27, arithmetic_slip 9, counting_over_or_under 1, misread_question 3 |
| level_2/number_theory | 40 | 72.5% | wrong_method 9, counting_over_or_under 1, answer_form_or_unboxed 1 |
| level_2/prealgebra | 103 | 72.8% | wrong_method 12, arithmetic_slip 10, misread_question 5, other 1 |
| level_2/precalculus | 3 | 33.3% | wrong_method 2 |
| level_3/algebra | 90 | 68.9% | wrong_method 20, arithmetic_slip 5, counting_over_or_under 1, misread_question 1, answer_form_or_unboxed 1 |
| level_3/calculus | 1 | 100.0% |  |
| level_3/counting_and_probability | 53 | 39.6% | wrong_method 18, arithmetic_slip 9, counting_over_or_under 5 |
| level_3/geometry | 73 | 45.2% | wrong_method 23, arithmetic_slip 12, counting_over_or_under 1, misread_question 4 |
| level_3/number_theory | 41 | 48.8% | wrong_method 11, arithmetic_slip 3, counting_over_or_under 4, misread_question 2, answer_form_or_unboxed 1 |
| level_3/prealgebra | 15 | 46.7% | wrong_method 2, arithmetic_slip 3, counting_over_or_under 2, misread_question 1 |
| level_3/precalculus | 15 | 46.7% | wrong_method 5, arithmetic_slip 1, counting_over_or_under 2 |
| level_4/algebra | 31 | 67.7% | wrong_method 6, arithmetic_slip 2, counting_over_or_under 2 |
| level_4/counting_and_probability | 25 | 40.0% | wrong_method 8, arithmetic_slip 3, counting_over_or_under 2, misread_question 2 |
| level_4/geometry | 44 | 29.5% | wrong_method 19, arithmetic_slip 7, counting_over_or_under 2, misread_question 3 |
| level_4/number_theory | 18 | 27.8% | wrong_method 8, arithmetic_slip 4, counting_over_or_under 1 |
| level_4/prealgebra | 3 | 0.0% | wrong_method 3 |
| level_4/precalculus | 16 | 43.8% | wrong_method 6, arithmetic_slip 2, counting_over_or_under 1 |
| level_5/algebra | 4 | 0.0% | wrong_method 3, arithmetic_slip 1 |
| level_5/counting_and_probability | 12 | 16.7% | wrong_method 4, arithmetic_slip 4, counting_over_or_under 2 |
| level_5/geometry | 10 | 20.0% | wrong_method 5, arithmetic_slip 3 |
| level_5/number_theory | 5 | 0.0% | wrong_method 2, arithmetic_slip 1, counting_over_or_under 2 |
| level_5/precalculus | 5 | 40.0% | wrong_method 1, arithmetic_slip 2 |
| level_6/algebra | 5 | 0.0% | wrong_method 1, arithmetic_slip 3, truncated 1 |
| level_6/counting_and_probability | 7 | 28.6% | wrong_method 4, arithmetic_slip 1 |
| level_6/geometry | 13 | 7.7% | wrong_method 12 |
| level_6/number_theory | 6 | 16.7% | wrong_method 4, truncated 1 |
| level_6/precalculus | 6 | 16.7% | wrong_method 4, counting_over_or_under 1 |
