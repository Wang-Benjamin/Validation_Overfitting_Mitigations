# Training error table

- Training answers: 1000 (514 correct, 486 wrong; accuracy 51.4%)
- Answers without \boxed{}: 2.7%
- Probably truncated (no \boxed{} and at least 10000 characters): 0.3%
- Wrong answers without a valid tag: 0

## Errors by type

| error type | count | share of errors | targeted |
|---|---|---|---|
| wrong_method | 314 | 64.6% | yes |
| arithmetic_slip | 98 | 20.2% | yes |
| counting_over_or_under | 33 | 6.8% | yes |
| misread_question | 24 | 4.9% | yes |
| answer_form_or_unboxed | 11 | 2.3% | yes |
| truncated | 5 | 1.0% | yes |
| other | 1 | 0.2% | no |

## Example causes

- wrong_method (harp/2004/AMC_10B/4): The model incorrectly computes the greatest common divisor (GCD) by taking the lowest powers of common prime factors, whereas the correct approach is to find the greatest common divisor by dividing the total product by the least common multiple of the possible bottom faces.
- wrong_method (harp/2024/AIME_I/3): The model incorrectly assumes that all multiples of 5 are losing positions for Alice, but the correct approach involves identifying all losing positions through dynamic programming or pattern analysis, which results in a different count of winning positions for Bob.
- wrong_method (harp/2004/AIME_II/13): The model incorrectly assumes similarity between triangles ABC and EBD without proper justification, leading to an incorrect area ratio calculation.
- arithmetic_slip (harp/1952/AHSME/24): The arithmetic in the calculation of the area using the shoelace formula is incorrect, leading to an incorrect final result.
- arithmetic_slip (harp/2023/AMC_8/12): The model incorrectly calculated the total shaded area as 4.75π instead of the correct 11/4 π, leading to an incorrect fraction of 19/36 instead of 11/36.
- arithmetic_slip (harp/1966/AHSME/23): The discriminant calculation contains an arithmetic error, specifically in the simplification of $16x^2 - 16x - 96$ to $x^2 - x - 6$ when dividing by 16.
- counting_over_or_under (harp/2022/AMC_12A/5): The model incorrectly assumes there are 4k points for each k, leading to an undercount of the total number of points.
- counting_over_or_under (harp/1985/AIME/12): The model incorrectly calculates the number of ways the bug can end at vertex A after 7 moves, leading to an incorrect value of n.
- counting_over_or_under (harp/2004/AMC_12B/23): The model counts all pairs $ (b, c) $ with $ b + c = 1002 $ and $ b, c > 0 $, but fails to account for the condition that $ b $ and $ c $ must not be integers, leading to an overcount.
- misread_question (harp/2009/AMC_12A/4): The model incorrectly identified 19 cents as the value that cannot be achieved, while the correct answer is 15 cents.
- misread_question (harp/1998/AHSME/1): The model incorrectly identified the top leftmost rectangle as the top rectangle (A) based on the Asymptote code, but the correct answer is E, indicating a misinterpretation of the diagram's layout or the question's requirements.
- misread_question (harp/1974/AHSME/9): The model incorrectly assumes the sequence starts at 2 and subtracts 1 to find the position of 1000, but the problem states the sequence starts at 2 and the position of 1000 is 1000 - 1 = 999, which is correct, but the model incorrectly determines the row and column based on this position without properly accounting for the row pattern.
- answer_form_or_unboxed (harp/1980/AHSME/27): The final answer is correctly identified as (E) none of these, but it is not boxed as required.
- answer_form_or_unboxed (harp/2002/AMC_8/18): The final answer is given as 120 minutes, but the correct answer should be expressed as 2 hours.
- answer_form_or_unboxed (harp/2001/AMC_12/5): The final answer is written as a product expression rather than the simplified factorial expression provided in the reference solution.
- truncated (harp/2023/AMC_10B/23): The answer stops before reaching a final answer, for example because it runs too long.
- truncated (harp/2016/AIME_I/10): The answer stops before reaching a final answer, for example because it runs too long.
- truncated (harp/2023/AMC_10A/23): The answer stops before reaching a final answer, for example because it runs too long.
- other (harp/1972/AHSME/1): The model's answer incorrectly states that the only right triangles are I, II, and III, but the reference solution confirms this is correct, indicating no error.

## Accuracy and errors by level and subject

| category | answers | accuracy | errors by type |
|---|---|---|---|
| level_1/algebra | 8 | 62.5% | wrong_method 1, arithmetic_slip 2 |
| level_1/counting_and_probability | 19 | 47.4% | wrong_method 7, arithmetic_slip 1, counting_over_or_under 1, misread_question 1 |
| level_1/geometry | 23 | 69.6% | wrong_method 5, arithmetic_slip 1, misread_question 1 |
| level_1/number_theory | 21 | 71.4% | wrong_method 3, arithmetic_slip 1, misread_question 2 |
| level_1/prealgebra | 96 | 77.1% | wrong_method 10, arithmetic_slip 11, answer_form_or_unboxed 1 |
| level_2/algebra | 64 | 70.3% | wrong_method 12, arithmetic_slip 2, counting_over_or_under 3, misread_question 2 |
| level_2/counting_and_probability | 38 | 65.8% | wrong_method 10, counting_over_or_under 3 |
| level_2/geometry | 75 | 45.3% | wrong_method 33, arithmetic_slip 5, counting_over_or_under 1, misread_question 1, other 1 |
| level_2/number_theory | 36 | 69.4% | wrong_method 6, arithmetic_slip 2, misread_question 2, answer_form_or_unboxed 1 |
| level_2/prealgebra | 73 | 67.1% | wrong_method 9, arithmetic_slip 5, counting_over_or_under 2, misread_question 6, answer_form_or_unboxed 2 |
| level_2/precalculus | 4 | 25.0% | wrong_method 2, arithmetic_slip 1 |
| level_3/algebra | 92 | 64.1% | wrong_method 20, arithmetic_slip 8, misread_question 3, answer_form_or_unboxed 2 |
| level_3/counting_and_probability | 43 | 44.2% | wrong_method 16, arithmetic_slip 6, counting_over_or_under 2 |
| level_3/geometry | 88 | 46.6% | wrong_method 34, arithmetic_slip 10, counting_over_or_under 1, misread_question 1, answer_form_or_unboxed 1 |
| level_3/number_theory | 39 | 43.6% | wrong_method 13, arithmetic_slip 5, counting_over_or_under 1, truncated 3 |
| level_3/prealgebra | 17 | 58.8% | wrong_method 3, arithmetic_slip 2, counting_over_or_under 1, answer_form_or_unboxed 1 |
| level_3/precalculus | 11 | 45.5% | wrong_method 1, arithmetic_slip 2, counting_over_or_under 2, misread_question 1 |
| level_4/algebra | 41 | 36.6% | wrong_method 16, arithmetic_slip 3, counting_over_or_under 2, misread_question 2, answer_form_or_unboxed 2, truncated 1 |
| level_4/counting_and_probability | 30 | 26.7% | wrong_method 16, arithmetic_slip 1, counting_over_or_under 5 |
| level_4/geometry | 46 | 45.7% | wrong_method 19, arithmetic_slip 6 |
| level_4/number_theory | 21 | 19.0% | wrong_method 10, arithmetic_slip 5, counting_over_or_under 2 |
| level_4/prealgebra | 2 | 0.0% | wrong_method 1, answer_form_or_unboxed 1 |
| level_4/precalculus | 18 | 22.2% | wrong_method 10, arithmetic_slip 1, counting_over_or_under 2, misread_question 1 |
| level_5/algebra | 9 | 11.1% | wrong_method 5, arithmetic_slip 2, truncated 1 |
| level_5/counting_and_probability | 9 | 11.1% | wrong_method 5, arithmetic_slip 1, counting_over_or_under 2 |
| level_5/geometry | 14 | 21.4% | wrong_method 7, arithmetic_slip 3, counting_over_or_under 1 |
| level_5/number_theory | 6 | 0.0% | wrong_method 3, arithmetic_slip 2, counting_over_or_under 1 |
| level_5/precalculus | 6 | 0.0% | wrong_method 4, arithmetic_slip 1, misread_question 1 |
| level_6/algebra | 12 | 25.0% | wrong_method 9 |
| level_6/counting_and_probability | 10 | 10.0% | wrong_method 9 |
| level_6/geometry | 14 | 0.0% | wrong_method 7, arithmetic_slip 6, counting_over_or_under 1 |
| level_6/number_theory | 8 | 25.0% | wrong_method 6 |
| level_6/precalculus | 7 | 28.6% | wrong_method 2, arithmetic_slip 3 |
