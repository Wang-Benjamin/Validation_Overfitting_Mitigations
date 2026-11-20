# Training error table

- Training answers: 1000 (535 correct, 465 wrong; accuracy 53.5%)
- Answers without \boxed{}: 1.7%
- Probably truncated (no \boxed{} and at least 10000 characters): 0.0%
- Wrong answers without a valid tag: 0

## Errors by type

| error type | count | share of errors | targeted |
|---|---|---|---|
| wrong_method | 296 | 63.7% | yes |
| arithmetic_slip | 95 | 20.4% | yes |
| counting_over_or_under | 37 | 8.0% | yes |
| misread_question | 23 | 4.9% | yes |
| answer_form_or_unboxed | 7 | 1.5% | yes |
| truncated | 4 | 0.9% | yes |
| other | 3 | 0.6% | no |

## Example causes

- wrong_method (harp/2007/AIME_II/5): The model used a summation approach to count the squares below the line, while the correct method involves using the gcd formula for counting intersected squares and then adjusting for the area below the line.
- wrong_method (harp/2007/AMC_10A/15): The model incorrectly assumes the distance from the center of the square to the center of a small circle is half the diagonal of the square, while the correct approach involves considering the arrangement of the circles and their distances from the center circle.
- wrong_method (harp/2018/AMC_8/23): The model used an incorrect combinatorial approach to count the number of triangles with no sides that are sides of the octagon, leading to an incorrect probability.
- arithmetic_slip (harp/1987/AHSME/25): The model incorrectly states that the minimum area is 1, whereas the correct minimum value of $|36y - 15x|$ is 3, leading to a minimum area of $\frac{3}{2}$.
- arithmetic_slip (harp/2001/AMC_10/22): The model incorrectly concludes that $y + z = 2v$ without knowing the value of $v$, but the reference solution correctly determines $v = 23$ and thus $y + z = 46$.
- arithmetic_slip (harp/2020/AIME_I/4): The model incorrectly calculated the sum of the digit sums as 86 instead of the correct value 93.
- counting_over_or_under (harp/2019/AIME_II/14): The model incorrectly identified $ n = 16 $ and $ n = 21 $ as valid values, but the correct values are $ n = 24 $ and $ n = 47 $, leading to an incorrect sum of 37 instead of 71.
- counting_over_or_under (harp/1960/AHSME/35): The model incorrectly counts the number of valid integer values for $ t_1 $ as 3, but the correct answer is 2.
- counting_over_or_under (harp/2021/AIME_I/10): The model incorrectly counts values of $k$ that produce $a_j$ in the form $\frac{t}{t+1}$, leading to an overcount and an incorrect final sum of 4032 instead of the correct answer 59.
- misread_question (harp/2010/AMC_8/3): The model incorrectly identified the highest price as occurring in Month 10 and the lowest price as occurring in Month 1, whereas the reference solution correctly identifies the highest price as occurring in Month 1 and the lowest price as occurring in Month 3.
- misread_question (harp/2009/AMC_12A/4): The model incorrectly assumes that 75 cents cannot be formed with four coins, but the question asks which total value could not be formed, and the correct answer is 15 cents.
- misread_question (harp/1995/AJHSME/12): The model incorrectly identified 2000 as the year that is not lucky, while the correct answer is 1994, indicating the model misread or misunderstood the question's requirements.
- answer_form_or_unboxed (harp/1985/AJHSME/8): The final answer is given as a numerical value 6 instead of the expression -3a as required.
- answer_form_or_unboxed (harp/1968/AHSME/22): The final answer is written as $\boxed{\frac{1}{2}}$ instead of $\boxed{\text{less than} \frac{1}{2}}$.
- answer_form_or_unboxed (harp/1991/AHSME/8): The model provided a numerical approximation of the answer instead of the exact expression in terms of π.
- truncated (harp/2023/AMC_10A/23): The answer stops before reaching a final answer, for example because it runs too long.
- truncated (harp/2003/AMC_12A/6): The answer stops before reaching a final answer, for example because it runs too long.
- truncated (harp/2009/AMC_12A/25): The answer stops before reaching a final answer, for example because it runs too long.
- other (harp/1962/AHSME/38): The model incorrectly concludes that the original population is a multiple of 49, while the correct answer is 7.
- other (harp/2000/AMC_10/21): The answer correctly identifies that only statement II must be true, but the explanation for statement III is incomplete and could be misinterpreted as suggesting that III is true when it is not necessarily so.
- other (harp/1953/AHSME/37): The answer correctly identifies the circumradius as $\frac{8\sqrt{15}}{5}$ and concludes that none of the answer choices match, selecting (E) as the correct answer, which matches the reference solution.

## Accuracy and errors by level and subject

| category | answers | accuracy | errors by type |
|---|---|---|---|
| level_1/algebra | 7 | 85.7% | arithmetic_slip 1 |
| level_1/counting_and_probability | 27 | 81.5% | wrong_method 2, counting_over_or_under 3 |
| level_1/geometry | 32 | 62.5% | wrong_method 10, arithmetic_slip 1, counting_over_or_under 1 |
| level_1/number_theory | 17 | 64.7% | wrong_method 3, arithmetic_slip 1, misread_question 2 |
| level_1/prealgebra | 84 | 73.8% | wrong_method 5, arithmetic_slip 10, misread_question 6, answer_form_or_unboxed 1 |
| level_2/algebra | 78 | 74.4% | wrong_method 13, arithmetic_slip 4, counting_over_or_under 2, answer_form_or_unboxed 1 |
| level_2/counting_and_probability | 38 | 63.2% | wrong_method 9, arithmetic_slip 2, counting_over_or_under 3 |
| level_2/geometry | 84 | 58.3% | wrong_method 26, arithmetic_slip 5, misread_question 2, answer_form_or_unboxed 1, truncated 1 |
| level_2/number_theory | 39 | 59.0% | wrong_method 11, arithmetic_slip 2, counting_over_or_under 1, misread_question 1, answer_form_or_unboxed 1 |
| level_2/prealgebra | 84 | 66.7% | wrong_method 15, arithmetic_slip 8, counting_over_or_under 1, misread_question 3, truncated 1 |
| level_2/precalculus | 5 | 60.0% | wrong_method 1, arithmetic_slip 1 |
| level_3/algebra | 70 | 65.7% | wrong_method 13, arithmetic_slip 6, counting_over_or_under 3, misread_question 2 |
| level_3/calculus | 1 | 100.0% |  |
| level_3/counting_and_probability | 51 | 37.3% | wrong_method 23, arithmetic_slip 4, counting_over_or_under 5 |
| level_3/geometry | 71 | 40.8% | wrong_method 28, arithmetic_slip 9, misread_question 3, answer_form_or_unboxed 1, other 1 |
| level_3/number_theory | 38 | 50.0% | wrong_method 11, arithmetic_slip 4, counting_over_or_under 3, truncated 1 |
| level_3/prealgebra | 17 | 41.2% | wrong_method 4, arithmetic_slip 4, misread_question 1, other 1 |
| level_3/precalculus | 15 | 66.7% | wrong_method 4, answer_form_or_unboxed 1 |
| level_4/algebra | 44 | 50.0% | wrong_method 10, arithmetic_slip 6, counting_over_or_under 4, misread_question 1, answer_form_or_unboxed 1 |
| level_4/calculus | 2 | 50.0% | wrong_method 1 |
| level_4/counting_and_probability | 28 | 28.6% | wrong_method 13, arithmetic_slip 4, counting_over_or_under 3 |
| level_4/geometry | 38 | 23.7% | wrong_method 24, arithmetic_slip 4, counting_over_or_under 1 |
| level_4/number_theory | 24 | 29.2% | wrong_method 10, arithmetic_slip 3, counting_over_or_under 2, misread_question 1, other 1 |
| level_4/prealgebra | 7 | 28.6% | wrong_method 4, arithmetic_slip 1 |
| level_4/precalculus | 17 | 29.4% | wrong_method 11, truncated 1 |
| level_5/algebra | 3 | 33.3% | wrong_method 1, misread_question 1 |
| level_5/counting_and_probability | 11 | 9.1% | wrong_method 7, arithmetic_slip 1, counting_over_or_under 2 |
| level_5/geometry | 14 | 21.4% | wrong_method 8, arithmetic_slip 3 |
| level_5/number_theory | 8 | 12.5% | wrong_method 4, arithmetic_slip 2, counting_over_or_under 1 |
| level_5/precalculus | 7 | 42.9% | wrong_method 3, arithmetic_slip 1 |
| level_6/algebra | 8 | 25.0% | wrong_method 5, arithmetic_slip 1 |
| level_6/counting_and_probability | 6 | 50.0% | wrong_method 2, arithmetic_slip 1 |
| level_6/geometry | 15 | 0.0% | wrong_method 12, arithmetic_slip 3 |
| level_6/number_theory | 4 | 0.0% | wrong_method 1, arithmetic_slip 2, counting_over_or_under 1 |
| level_6/precalculus | 6 | 33.3% | wrong_method 2, arithmetic_slip 1, counting_over_or_under 1 |
