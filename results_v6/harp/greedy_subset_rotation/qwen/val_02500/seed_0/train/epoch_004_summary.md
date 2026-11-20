# Training error table

- Training answers: 1000 (538 correct, 462 wrong; accuracy 53.8%)
- Answers without \boxed{}: 1.4%
- Probably truncated (no \boxed{} and at least 10000 characters): 0.2%
- Wrong answers without a valid tag: 1

## Errors by type

| error type | count | share of errors | targeted |
|---|---|---|---|
| wrong_method | 300 | 64.9% | yes |
| arithmetic_slip | 91 | 19.7% | yes |
| counting_over_or_under | 36 | 7.8% | yes |
| misread_question | 22 | 4.8% | yes |
| answer_form_or_unboxed | 9 | 1.9% | yes |
| other | 3 | 0.6% | no |
| truncated | 1 | 0.2% | yes |

## Example causes

- wrong_method (harp/2010/AMC_10B/15): The model assumes minimizing incorrect answers to maximize correct answers, but the reference solution uses an inequality approach to find the maximum number of correct answers directly.
- wrong_method (harp/2024/AIME_II/8): The model incorrectly assumes that the radius of the circle of tangency is the difference or sum of the sphere's radius and the torus's radius, whereas the correct approach involves using the geometry of the torus and sphere tangency to find the radii of the circles of tangency.
- wrong_method (harp/2016/AMC_8/23): The model incorrectly assumes that triangle CED is equilateral, leading to an incorrect angle measure of 60 degrees instead of the correct 120 degrees.
- arithmetic_slip (harp/1986/AHSME/9): The cancellation step incorrectly assumes only the first numerator (1) and the last denominator (10^2) remain, but the correct simplification results in $\frac{1}{10} \cdot \frac{11}{2} = \frac{11}{20}$.
- arithmetic_slip (harp/2013/AIME_II/10): The model incorrectly calculates the maximum area as $4\sqrt{13}$ and later rewrites it as $\frac{16 - 4\sqrt{13}}{1}$, which is not the correct maximum area as determined by the reference solution.
- arithmetic_slip (harp/2023/AIME_I/13): The model incorrectly calculates the third diagonal as $\sqrt{21 + 31 + 12}$ and $\sqrt{21 + 31 - 12}$, which is not a valid method for finding the third diagonal of a parallelepiped.
- counting_over_or_under (harp/1997/AHSME/8): The model only counts n = 24 and n = 48 as valid values, but the reference solution shows that there are 2 + 4 = 6 values where buying more books is cheaper.
- counting_over_or_under (harp/2021_Fall/AMC_12A/20): The model missed the numbers 36 and 48, which also satisfy the condition $ f_{50}(n) = 12 $.
- counting_over_or_under (harp/2022/AMC_10A/17): The model counted 9 solutions where all digits are the same and 4 additional solutions, totaling 13, but the model's answer is 12, indicating one solution was missed.
- misread_question (harp/1956/AHSME/48): The answer provides specific integer values for $p$ (5, 9, 35) instead of the correct answer which states that $p$ must be at least 3 and no more than 35.
- misread_question (harp/2010/AMC_12A/13): The model incorrectly assumes that $k = 0$ is a valid case where the graphs do not intersect, but the reference solution shows that when $k = 0$, the graphs actually intersect at the origin.
- misread_question (harp/2015/AMC_10A/3): The model incorrectly assumes the number of toothpicks for a 1-step staircase is 2, while the reference solution indicates a 1-step staircase requires 4 toothpicks.
- answer_form_or_unboxed (harp/2004/AMC_10B/15): The final answer is given as 115 cents instead of the correct dollar amount $\textdollar 1.15$.
- answer_form_or_unboxed (harp/1996/AHSME/18): The final answer is given as 2.83, but the correct final answer is $2\sqrt{2}$.
- answer_form_or_unboxed (harp/1956/AHSME/42): The final answer is incorrectly boxed as 0 instead of being correctly stated as 'no root'.
- other (harp/2012/AMC_8/1): The answer is correct but the reference solution uses a different formatting for the final answer.
- other (harp/2012/AMC_8/14): The model's answer is correct but the reference solution is not properly formatted, using a different style for the final answer.
- truncated (harp/2013/AMC_12B/14): The answer stops before reaching a final answer, for example because it runs too long.

## Accuracy and errors by level and subject

| category | answers | accuracy | errors by type |
|---|---|---|---|
| level_1/algebra | 6 | 83.3% | wrong_method 1 |
| level_1/counting_and_probability | 24 | 66.7% | wrong_method 3, arithmetic_slip 1, counting_over_or_under 2, misread_question 1, other 1 |
| level_1/geometry | 39 | 61.5% | wrong_method 11, arithmetic_slip 1, counting_over_or_under 2, misread_question 1 |
| level_1/number_theory | 17 | 76.5% | wrong_method 3, misread_question 1 |
| level_1/prealgebra | 87 | 80.5% | wrong_method 7, arithmetic_slip 5, counting_over_or_under 3, misread_question 1, other 1 |
| level_2/algebra | 82 | 70.7% | wrong_method 12, arithmetic_slip 6, counting_over_or_under 2, misread_question 2, answer_form_or_unboxed 2 |
| level_2/counting_and_probability | 40 | 75.0% | wrong_method 7, arithmetic_slip 2, counting_over_or_under 1 |
| level_2/geometry | 78 | 50.0% | wrong_method 30, arithmetic_slip 5, counting_over_or_under 1, misread_question 2, answer_form_or_unboxed 1 |
| level_2/number_theory | 40 | 70.0% | wrong_method 5, arithmetic_slip 4, counting_over_or_under 3 |
| level_2/prealgebra | 77 | 72.7% | wrong_method 10, arithmetic_slip 6, counting_over_or_under 2, misread_question 2, answer_form_or_unboxed 1 |
| level_2/precalculus | 2 | 0.0% | wrong_method 1, arithmetic_slip 1 |
| level_3/algebra | 78 | 52.6% | wrong_method 19, arithmetic_slip 8, counting_over_or_under 4, misread_question 4, answer_form_or_unboxed 1, truncated 1 |
| level_3/counting_and_probability | 45 | 46.7% | wrong_method 17, arithmetic_slip 2, counting_over_or_under 5 |
| level_3/geometry | 82 | 42.7% | wrong_method 30, arithmetic_slip 14, misread_question 2, answer_form_or_unboxed 1 |
| level_3/number_theory | 37 | 56.8% | wrong_method 8, arithmetic_slip 5, counting_over_or_under 2, misread_question 1 |
| level_3/prealgebra | 14 | 64.3% | wrong_method 2, arithmetic_slip 1, misread_question 1, answer_form_or_unboxed 1 |
| level_3/precalculus | 18 | 55.6% | wrong_method 5, arithmetic_slip 3 |
| level_4/algebra | 37 | 37.8% | wrong_method 15, arithmetic_slip 4, counting_over_or_under 2, misread_question 1, answer_form_or_unboxed 1 |
| level_4/calculus | 1 | 0.0% | arithmetic_slip 1 |
| level_4/counting_and_probability | 27 | 40.7% | wrong_method 12, arithmetic_slip 1, counting_over_or_under 2, misread_question 1 |
| level_4/geometry | 47 | 27.7% | wrong_method 28, arithmetic_slip 6 |
| level_4/number_theory | 16 | 31.2% | wrong_method 6, arithmetic_slip 2, counting_over_or_under 3 |
| level_4/prealgebra | 3 | 33.3% | wrong_method 2 |
| level_4/precalculus | 19 | 36.8% | wrong_method 9, arithmetic_slip 1, misread_question 1, other 1 |
| level_5/algebra | 5 | 20.0% | wrong_method 3, arithmetic_slip 1 |
| level_5/counting_and_probability | 11 | 18.2% | wrong_method 6, arithmetic_slip 1, counting_over_or_under 2 |
| level_5/geometry | 12 | 0.0% | wrong_method 7, arithmetic_slip 3, misread_question 1, answer_form_or_unboxed 1 |
| level_5/number_theory | 6 | 33.3% | wrong_method 4 |
| level_5/precalculus | 8 | 12.5% | wrong_method 6, arithmetic_slip 1 |
| level_6/algebra | 8 | 12.5% | wrong_method 4, arithmetic_slip 3 |
| level_6/counting_and_probability | 9 | 11.1% | wrong_method 7, arithmetic_slip 1 |
| level_6/geometry | 13 | 0.0% | wrong_method 13 |
| level_6/number_theory | 6 | 33.3% | wrong_method 3, arithmetic_slip 1 |
| level_6/precalculus | 6 | 16.7% | wrong_method 4, arithmetic_slip 1 |
