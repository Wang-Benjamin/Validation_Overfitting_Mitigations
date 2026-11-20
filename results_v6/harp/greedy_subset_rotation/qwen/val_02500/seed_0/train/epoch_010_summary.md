# Training error table

- Training answers: 1000 (532 correct, 468 wrong; accuracy 53.2%)
- Answers without \boxed{}: 2.1%
- Probably truncated (no \boxed{} and at least 10000 characters): 0.0%
- Wrong answers without a valid tag: 0

## Errors by type

| error type | count | share of errors | targeted |
|---|---|---|---|
| wrong_method | 276 | 59.0% | yes |
| arithmetic_slip | 107 | 22.9% | yes |
| counting_over_or_under | 38 | 8.1% | yes |
| misread_question | 23 | 4.9% | yes |
| answer_form_or_unboxed | 14 | 3.0% | yes |
| other | 6 | 1.3% | no |
| truncated | 4 | 0.9% | yes |

## Example causes

- wrong_method (harp/2008/AIME_II/11): The model used an incorrect approach that led to an invalid quadratic equation and ultimately an incorrect answer.
- wrong_method (harp/2013/AMC_10A/20): The model incorrectly assumes the swept area is the area of the square plus four triangles with base and height of 1/2, whereas the correct solution involves calculating the area of semicircles and specific parallelograms formed during the rotation.
- wrong_method (harp/2010/AMC_12B/11): The model incorrectly assumes that only palindromes with $ a_2 = 0 $ are divisible by 7, missing the additional cases where $ a_2 = 7 $ or other values that make the palindrome divisible by 7.
- arithmetic_slip (harp/2022/AMC_12A/24): The calculation $4^4$ is incorrectly evaluated as 256, but $4^4 = 256$ is actually correct, so this is not the error. The error is in the logic that leads to the conclusion that the answer is 1280, whereas the correct answer is 1296, indicating a misapplication of constraints or a missing case.
- arithmetic_slip (harp/2010/AIME_II/9): The calculation of the area ratio as $\frac{1}{3}$ is incorrect; the correct ratio is $\frac{4}{7}$.
- arithmetic_slip (harp/2024/AIME_II/13): The calculation of the resultant or the final product leads to an incorrect value of 762 instead of the correct value 321.
- counting_over_or_under (harp/1990/AJHSME/15): The model incorrectly counts the number of exposed sides as 12, when the correct number is 10.
- counting_over_or_under (harp/2016/AMC_8/21): The model incorrectly counts 6 sequences where all reds are drawn before both greens out of 10 total sequences, but the correct count is 4 sequences where all reds are drawn before both greens.
- counting_over_or_under (harp/1995/AIME/11): The model incorrectly counts the number of divisors less than or equal to 1995 as 41, but the correct count is 40 because the square root (1995) is only counted once, and the total number of divisors is 81, leading to 40 valid pairs where $a < c$.
- misread_question (harp/1982/AHSME/22): The model answered for the length of the ladder $ a $, but the question asked for the width $ w $ of the alley.
- misread_question (harp/2009/AMC_12B/15): The model answer incorrectly assumes that the equations are not provided, but the correct solution identifies that the equation $3(1 + r/10)^x = 7$ is the one with the largest solution $x$.
- misread_question (harp/2002/AMC_12A/8): The model incorrectly identified the flag's components as a blue square, a red square, and four white squares, while the reference solution correctly identifies the blue area as 8 triangles (or 4 squares) and the white area as 12 squares.
- answer_form_or_unboxed (harp/1975/AHSME/7): The final answer is incorrectly boxed as 0 instead of stating that there are no non-zero real numbers x for which the expression is a positive integer.
- answer_form_or_unboxed (harp/2004/AMC_10B/15): The final answer is given as 115 cents instead of the correct monetary format $\textdollar 1.15$.
- answer_form_or_unboxed (harp/2006/AMC_10A/11): The final answer is provided in a formatted text box instead of the required \boxed{} format.
- other (harp/2012/AMC_8/14): The answer is correct but the model's explanation is redundant and not necessarily wrong, so it falls under 'other' as none of the specific error types apply.
- other (harp/2008/AIME_II/14): The model incorrectly concludes that $\rho^2 = \frac{5}{2}$, but the correct value is $\frac{4}{3}$, leading to the wrong final answer of 7.
- other (harp/1960/AHSME/14): The model's answer correctly identifies that the equation has a unique solution when $b \neq 3$, but the explanation is less concise and more verbose compared to the reference solution, which directly states the condition for a unique solution.
- truncated (harp/1993/AIME/3): The answer stops before reaching a final answer, for example because it runs too long.
- truncated (harp/2022/AMC_12A/9): The answer stops before reaching a final answer, for example because it runs too long.
- truncated (harp/1975/AHSME/21): The answer stops before reaching a final answer, for example because it runs too long.

## Accuracy and errors by level and subject

| category | answers | accuracy | errors by type |
|---|---|---|---|
| level_1/algebra | 11 | 63.6% | wrong_method 2, arithmetic_slip 2 |
| level_1/counting_and_probability | 27 | 70.4% | wrong_method 4, counting_over_or_under 3, other 1 |
| level_1/geometry | 36 | 52.8% | wrong_method 12, arithmetic_slip 2, counting_over_or_under 2, misread_question 1 |
| level_1/number_theory | 25 | 64.0% | wrong_method 5, arithmetic_slip 2, counting_over_or_under 1, misread_question 1 |
| level_1/prealgebra | 85 | 78.8% | wrong_method 5, arithmetic_slip 8, counting_over_or_under 2, misread_question 1, answer_form_or_unboxed 2 |
| level_2/algebra | 70 | 77.1% | wrong_method 5, arithmetic_slip 5, counting_over_or_under 1, misread_question 1, answer_form_or_unboxed 3, other 1 |
| level_2/counting_and_probability | 43 | 53.5% | wrong_method 8, arithmetic_slip 1, counting_over_or_under 7, misread_question 2, other 1, truncated 1 |
| level_2/geometry | 71 | 53.5% | wrong_method 23, arithmetic_slip 7, misread_question 1, answer_form_or_unboxed 1, other 1 |
| level_2/number_theory | 28 | 75.0% | wrong_method 5, counting_over_or_under 2 |
| level_2/prealgebra | 90 | 70.0% | wrong_method 7, arithmetic_slip 10, counting_over_or_under 3, misread_question 6, answer_form_or_unboxed 1 |
| level_2/precalculus | 3 | 66.7% | wrong_method 1 |
| level_3/algebra | 88 | 58.0% | wrong_method 20, arithmetic_slip 6, counting_over_or_under 2, misread_question 3, answer_form_or_unboxed 3, truncated 3 |
| level_3/calculus | 1 | 100.0% |  |
| level_3/counting_and_probability | 46 | 43.5% | wrong_method 21, arithmetic_slip 3, counting_over_or_under 1, misread_question 1 |
| level_3/geometry | 86 | 45.3% | wrong_method 31, arithmetic_slip 13, misread_question 3 |
| level_3/number_theory | 37 | 45.9% | wrong_method 9, arithmetic_slip 6, counting_over_or_under 3, misread_question 1, answer_form_or_unboxed 1 |
| level_3/prealgebra | 19 | 47.4% | wrong_method 3, arithmetic_slip 3, counting_over_or_under 1, answer_form_or_unboxed 2, other 1 |
| level_3/precalculus | 14 | 64.3% | wrong_method 3, arithmetic_slip 1, answer_form_or_unboxed 1 |
| level_4/algebra | 46 | 45.7% | wrong_method 16, arithmetic_slip 7, counting_over_or_under 1, misread_question 1 |
| level_4/counting_and_probability | 28 | 25.0% | wrong_method 16, arithmetic_slip 5 |
| level_4/geometry | 41 | 29.3% | wrong_method 17, arithmetic_slip 12 |
| level_4/number_theory | 19 | 36.8% | wrong_method 7, arithmetic_slip 2, counting_over_or_under 2, misread_question 1 |
| level_4/prealgebra | 1 | 100.0% |  |
| level_4/precalculus | 11 | 18.2% | wrong_method 6, counting_over_or_under 3 |
| level_5/algebra | 8 | 25.0% | wrong_method 4, arithmetic_slip 2 |
| level_5/counting_and_probability | 5 | 0.0% | wrong_method 3, arithmetic_slip 1, counting_over_or_under 1 |
| level_5/geometry | 9 | 11.1% | wrong_method 7, arithmetic_slip 1 |
| level_5/number_theory | 8 | 25.0% | wrong_method 5, arithmetic_slip 1 |
| level_5/precalculus | 6 | 0.0% | wrong_method 5, counting_over_or_under 1 |
| level_6/algebra | 3 | 0.0% | wrong_method 1, counting_over_or_under 1, other 1 |
| level_6/counting_and_probability | 5 | 20.0% | wrong_method 4 |
| level_6/geometry | 18 | 0.0% | wrong_method 15, arithmetic_slip 3 |
| level_6/number_theory | 2 | 0.0% | wrong_method 1, arithmetic_slip 1 |
| level_6/precalculus | 10 | 10.0% | wrong_method 5, arithmetic_slip 3, counting_over_or_under 1 |
