# Training error table

- Training answers: 1000 (554 correct, 446 wrong; accuracy 55.4%)
- Answers without \boxed{}: 1.4%
- Probably truncated (no \boxed{} and at least 10000 characters): 0.1%
- Wrong answers without a valid tag: 0

## Errors by type

| error type | count | share of errors | targeted |
|---|---|---|---|
| wrong_method | 280 | 62.8% | yes |
| arithmetic_slip | 101 | 22.6% | yes |
| counting_over_or_under | 26 | 5.8% | yes |
| misread_question | 23 | 5.2% | yes |
| answer_form_or_unboxed | 9 | 2.0% | yes |
| other | 4 | 0.9% | no |
| truncated | 2 | 0.4% | yes |
| geometry_setup | 1 | 0.2% | yes |

## Example causes

- wrong_method (harp/2016/AIME_II/15): The model incorrectly assumes a specific form for $ x_i $ without justifying it, leading to an incorrect value for $ x_2 $.
- wrong_method (harp/1995/AJHSME/4): Sue is supposed to subtract 1 from the number Ben gave her (14), not from the original number Ben thought of (6).
- wrong_method (harp/2021/AMC_12A/2): The model correctly identifies that $ab = 0$ is a necessary condition but fails to recognize that the original equation requires $a + b \geq 0$ as a separate condition, which is essential for the equality to hold.
- arithmetic_slip (harp/1962/AHSME/7): The model incorrectly simplifies $\frac{1}{2}(180 - A)$ to $90^\circ - \frac{1}{2} \angle BAC$ instead of recognizing that $\frac{1}{2}(180 - A)$ is equivalent to $90^\circ - \frac{1}{2} A$.
- arithmetic_slip (harp/2022/AMC_12B/2): The model incorrectly uses the value of $s = 5$ as the height, when the correct height is 4, leading to an area of 25 instead of 20.
- arithmetic_slip (harp/1993/AIME/3): The calculation of $ S_{12} = 220 + 5x $ with $ x = 142 $ results in an incorrect value, leading to an incorrect total fish count.
- counting_over_or_under (harp/2004/AIME_I/15): The model incorrectly counts the number of positive integers $ x $ such that $ d(x) = 20 $ as 2048, which is wrong.
- counting_over_or_under (harp/2003/AIME_I/8): The model assumes specific values for $ a $ and $ b $ without properly solving the equation to find all possible solutions, leading to an incorrect sum of 37 instead of the correct answer 129.
- counting_over_or_under (harp/2003/AMC_12B/23): The calculation of the number of integers from 319 to 3183 inclusive is incorrect, as it should be approximately 2900 rather than 2865.
- misread_question (harp/2000/AMC_8/8): The model incorrectly identified the visible dots as 1+1+2+2+1+1+1 = 9, but the reference solution states that the visible dots total 22.
- misread_question (harp/2003/AMC_12B/4): The model incorrectly converted the swath width and overlap to feet, leading to an incorrect effective width of each cut.
- misread_question (harp/2009/AMC_12B/18): The model incorrectly assumes the time interval is [600, 660] seconds but the problem specifies a random time between 10 minutes (600 seconds) and 11 minutes (660 seconds), yet the model fails to correctly calculate the time intervals when each runner is in the picture during this period.
- answer_form_or_unboxed (harp/2017/AMC_10A/12): The final answer is not in the required boxed format.
- answer_form_or_unboxed (harp/1990/AHSME/1): The model answer chooses only $x = 8$ instead of both $x = 8$ and $x = -8$, even though both are valid solutions.
- answer_form_or_unboxed (harp/1960/AHSME/12): The final answer is provided in a detailed description rather than the simple boxed answer 'a circle'.
- other (harp/2019/AMC_12B/22): The answer provides an approximate reasoning and concludes with the correct choice C, but the detailed steps and justification are not fully aligned with the reference solution's rigorous mathematical approach.
- other (harp/2012/AMC_8/14): The answer is correct but the model's explanation is unnecessarily verbose and includes redundant steps that are not necessary for solving the problem.
- other (harp/2015/AMC_12B/18): The model incorrectly states that the range is all integers greater than or equal to 4, while the correct answer is the set of integers greater than 3.
- truncated (harp/1992/AHSME/20): The answer stops before reaching a final answer, for example because it runs too long.
- truncated (harp/2012/AMC_8/1): The answer stops before reaching a final answer, for example because it runs too long.
- geometry_setup (harp/1952/AHSME/24): Point E is incorrectly identified as (10, 0) instead of (10, 7.2) based on the coordinates of C and the perpendicular from D to AB.

## Accuracy and errors by level and subject

| category | answers | accuracy | errors by type |
|---|---|---|---|
| level_1/algebra | 7 | 71.4% | wrong_method 2 |
| level_1/counting_and_probability | 26 | 73.1% | wrong_method 5, arithmetic_slip 1, other 1 |
| level_1/geometry | 36 | 47.2% | wrong_method 13, arithmetic_slip 5, counting_over_or_under 1 |
| level_1/number_theory | 18 | 66.7% | wrong_method 1, arithmetic_slip 3, misread_question 2 |
| level_1/prealgebra | 81 | 70.4% | wrong_method 10, arithmetic_slip 5, counting_over_or_under 1, misread_question 5, answer_form_or_unboxed 2, truncated 1 |
| level_2/algebra | 64 | 78.1% | wrong_method 10, arithmetic_slip 2, answer_form_or_unboxed 1, other 1 |
| level_2/counting_and_probability | 37 | 62.2% | wrong_method 10, arithmetic_slip 2, counting_over_or_under 2 |
| level_2/geometry | 71 | 57.7% | wrong_method 17, arithmetic_slip 9, misread_question 2, answer_form_or_unboxed 2 |
| level_2/number_theory | 40 | 75.0% | wrong_method 3, arithmetic_slip 4, counting_over_or_under 2, misread_question 1 |
| level_2/prealgebra | 87 | 71.3% | wrong_method 10, arithmetic_slip 7, counting_over_or_under 3, misread_question 3, answer_form_or_unboxed 2 |
| level_2/precalculus | 4 | 75.0% | wrong_method 1 |
| level_3/algebra | 74 | 60.8% | wrong_method 16, arithmetic_slip 9, counting_over_or_under 1, misread_question 2, answer_form_or_unboxed 1 |
| level_3/counting_and_probability | 51 | 52.9% | wrong_method 19, arithmetic_slip 2, counting_over_or_under 2, misread_question 1 |
| level_3/geometry | 86 | 47.7% | wrong_method 30, arithmetic_slip 11, counting_over_or_under 1, misread_question 1, truncated 1, geometry_setup 1 |
| level_3/number_theory | 53 | 56.6% | wrong_method 13, arithmetic_slip 4, counting_over_or_under 1, misread_question 3, answer_form_or_unboxed 1, other 1 |
| level_3/prealgebra | 14 | 50.0% | wrong_method 5, arithmetic_slip 2 |
| level_3/precalculus | 18 | 61.1% | wrong_method 4, arithmetic_slip 2, misread_question 1 |
| level_4/algebra | 48 | 47.9% | wrong_method 13, arithmetic_slip 9, counting_over_or_under 2, other 1 |
| level_4/calculus | 1 | 100.0% |  |
| level_4/counting_and_probability | 27 | 18.5% | wrong_method 14, arithmetic_slip 5, counting_over_or_under 2, misread_question 1 |
| level_4/geometry | 44 | 36.4% | wrong_method 24, arithmetic_slip 4 |
| level_4/number_theory | 25 | 36.0% | wrong_method 9, arithmetic_slip 5, counting_over_or_under 2 |
| level_4/prealgebra | 3 | 33.3% | wrong_method 2 |
| level_4/precalculus | 17 | 35.3% | wrong_method 8, arithmetic_slip 2, counting_over_or_under 1 |
| level_5/algebra | 4 | 25.0% | wrong_method 3 |
| level_5/counting_and_probability | 8 | 12.5% | wrong_method 6, misread_question 1 |
| level_5/geometry | 9 | 33.3% | wrong_method 5, arithmetic_slip 1 |
| level_5/number_theory | 4 | 25.0% | wrong_method 1, arithmetic_slip 1, counting_over_or_under 1 |
| level_5/precalculus | 3 | 33.3% | wrong_method 2 |
| level_6/algebra | 4 | 25.0% | wrong_method 3 |
| level_6/counting_and_probability | 8 | 25.0% | wrong_method 3, arithmetic_slip 1, counting_over_or_under 2 |
| level_6/geometry | 15 | 0.0% | wrong_method 12, arithmetic_slip 3 |
| level_6/number_theory | 9 | 11.1% | wrong_method 5, arithmetic_slip 1, counting_over_or_under 2 |
| level_6/precalculus | 4 | 50.0% | wrong_method 1, arithmetic_slip 1 |
