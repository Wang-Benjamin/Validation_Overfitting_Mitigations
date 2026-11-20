# Training error table

- Training answers: 1000 (545 correct, 455 wrong; accuracy 54.5%)
- Answers without \boxed{}: 2.1%
- Probably truncated (no \boxed{} and at least 10000 characters): 0.3%
- Wrong answers without a valid tag: 2

## Errors by type

| error type | count | share of errors | targeted |
|---|---|---|---|
| wrong_method | 282 | 62.0% | yes |
| arithmetic_slip | 111 | 24.4% | yes |
| counting_over_or_under | 27 | 5.9% | yes |
| misread_question | 18 | 4.0% | yes |
| answer_form_or_unboxed | 9 | 2.0% | yes |
| other | 4 | 0.9% | no |
| truncated | 4 | 0.9% | yes |

## Example causes

- wrong_method (harp/1996/AHSME/24): The model incorrectly assumes that the number of 1's is equal to the number of blocks, but the actual sequence alternates between 1's and blocks of 2's, so the number of 1's is not necessarily equal to the number of blocks.
- wrong_method (harp/2010/AMC_12A/22): The model incorrectly assumes the minimum occurs at the median of $\frac{1}{k}$ values, whereas the correct approach involves finding the value of $m$ where the sum of slopes changes sign, leading to the minimum value of 49.
- wrong_method (harp/2023/AMC_12B/20): The model incorrectly assumes the probability is $\frac{\pi}{12}$ without properly deriving it through geometric probability or vector addition principles.
- arithmetic_slip (harp/2019/AMC_12A/21): The model incorrectly simplifies the product $ S \cdot T $ by assuming $ 5z \cdot 5\frac{1}{z} = 25 $, but the actual computation should account for the full expression $ (5z + 3z^4 + 3) \cdot 5\frac{1}{z} $, which results in 36 rather than 25.
- arithmetic_slip (harp/2000/AMC_10/7): The model incorrectly assumes the length of $DB$ is $\sqrt{x^2 + 1}$ without determining $x$ and instead directly uses a value of 2, which is not justified by the given information.
- arithmetic_slip (harp/2002/AMC_12B/21): The model incorrectly calculated the number of multiples as 11, 13, and 14 instead of 10, 12, and 13 respectively for the LCMs 182, 154, and 143.
- counting_over_or_under (harp/2012/AMC_12A/14): The model incorrectly adds the area of the sectors (3π) to the area of the hexagon (6√3), but the reference solution subtracts one sector (π) to get the correct area of the enclosed curve.
- counting_over_or_under (harp/2003/AIME_I/3): The model incorrectly counts the occurrences of each number as 7, 6, 5, etc., when in reality the correct counts should be based on the position in the sorted list and the number of elements that come after it.
- counting_over_or_under (harp/2021/AMC_12A/12): The model incorrectly counts the number of ways to choose combinations of roots, leading to an incorrect total sum for B.
- misread_question (harp/1959/AHSME/42): The model incorrectly identifies statement (1) as true when it should be false, and incorrectly identifies statement (4) as true when it should be true, indicating a misread or misunderstanding of the statements.
- misread_question (harp/2020/AMC_12A/16): The model solved for the distance $ d $ in a large square of side 2020, but the correct problem is to find $ d $ such that the probability is $ \frac{1}{2} $ within a unit square, not the entire large square.
- misread_question (harp/1990/AJHSME/4): The model answer concludes that 2 cannot be the units digit of a square number, but the correct answer is 8, indicating the model misidentified the incorrect digit.
- answer_form_or_unboxed (harp/1991/AHSME/6): The final answer is correctly calculated as $x^{7/8}$ but should be expressed as $\sqrt[8]{x^7}$ in the boxed format.
- answer_form_or_unboxed (harp/2021_Fall/AMC_10A/16): The final answer is given as \boxed{\frac{1}{2}} but the correct answer should be \boxed{\text{ the point }(\dfrac12, 0)}.
- answer_form_or_unboxed (harp/1977/AHSME/25): The final answer is correctly determined as 250, but the answer is given as (E) none of the above, which is correct, and the final answer is properly boxed as (E).
- other (harp/2015/AMC_8/11): The model's answer is correct but the explanation is unnecessarily verbose and the reference solution is more concise, but there is no actual error in the model's answer.
- other (harp/2016/AMC_8/19): The model's answer correctly calculates the largest integer as 424, but the reference solution provides a different approach that also arrives at the same answer, indicating that the model's method is correct but the error type is not clearly defined among the given options.
- truncated (harp/1997/AHSME/28): The answer stops before reaching a final answer, for example because it runs too long.
- truncated (harp/1996/AHSME/29): The answer stops before reaching a final answer, for example because it runs too long.
- truncated (harp/2020/AMC_12B/17): The answer stops before reaching a final answer, for example because it runs too long.

## Accuracy and errors by level and subject

| category | answers | accuracy | errors by type |
|---|---|---|---|
| level_1/algebra | 11 | 63.6% | arithmetic_slip 4 |
| level_1/counting_and_probability | 25 | 88.0% | wrong_method 1, counting_over_or_under 1, other 1 |
| level_1/geometry | 29 | 62.1% | wrong_method 7, arithmetic_slip 3, counting_over_or_under 1 |
| level_1/number_theory | 20 | 55.0% | wrong_method 2, arithmetic_slip 4, misread_question 2, other 1 |
| level_1/prealgebra | 76 | 67.1% | wrong_method 13, arithmetic_slip 9, counting_over_or_under 1, answer_form_or_unboxed 1, other 1 |
| level_2/algebra | 71 | 74.6% | wrong_method 10, arithmetic_slip 5, misread_question 2, answer_form_or_unboxed 1 |
| level_2/counting_and_probability | 54 | 70.4% | wrong_method 9, arithmetic_slip 4, counting_over_or_under 2, answer_form_or_unboxed 1 |
| level_2/geometry | 87 | 57.5% | wrong_method 29, arithmetic_slip 6, counting_over_or_under 1, answer_form_or_unboxed 1 |
| level_2/number_theory | 43 | 76.7% | wrong_method 3, arithmetic_slip 5, counting_over_or_under 1, misread_question 1 |
| level_2/prealgebra | 66 | 71.2% | wrong_method 9, arithmetic_slip 6, counting_over_or_under 1, misread_question 2, answer_form_or_unboxed 1 |
| level_2/precalculus | 1 | 100.0% |  |
| level_3/algebra | 72 | 63.9% | wrong_method 14, arithmetic_slip 8, counting_over_or_under 1, misread_question 1, answer_form_or_unboxed 1, truncated 1 |
| level_3/counting_and_probability | 55 | 41.8% | wrong_method 21, arithmetic_slip 5, counting_over_or_under 5, answer_form_or_unboxed 1 |
| level_3/geometry | 91 | 46.2% | wrong_method 31, arithmetic_slip 14, counting_over_or_under 1, misread_question 3 |
| level_3/number_theory | 32 | 65.6% | wrong_method 4, arithmetic_slip 5, counting_over_or_under 2 |
| level_3/prealgebra | 16 | 56.2% | wrong_method 4, arithmetic_slip 3 |
| level_3/precalculus | 18 | 61.1% | wrong_method 4, arithmetic_slip 3 |
| level_4/algebra | 45 | 40.0% | wrong_method 16, arithmetic_slip 7, counting_over_or_under 3, misread_question 1 |
| level_4/calculus | 1 | 100.0% |  |
| level_4/counting_and_probability | 30 | 26.7% | wrong_method 14, arithmetic_slip 4, counting_over_or_under 3, truncated 1 |
| level_4/geometry | 40 | 27.5% | wrong_method 22, arithmetic_slip 5, misread_question 2 |
| level_4/number_theory | 17 | 23.5% | wrong_method 5, arithmetic_slip 3, counting_over_or_under 1, misread_question 2, answer_form_or_unboxed 1, truncated 1 |
| level_4/prealgebra | 3 | 100.0% |  |
| level_4/precalculus | 16 | 31.2% | wrong_method 8, arithmetic_slip 1, misread_question 1, other 1 |
| level_5/algebra | 7 | 28.6% | wrong_method 4, arithmetic_slip 1 |
| level_5/counting_and_probability | 9 | 11.1% | wrong_method 7, misread_question 1 |
| level_5/geometry | 11 | 18.2% | wrong_method 6, arithmetic_slip 1, counting_over_or_under 2 |
| level_5/number_theory | 8 | 12.5% | wrong_method 6, arithmetic_slip 1 |
| level_5/precalculus | 8 | 12.5% | wrong_method 4, arithmetic_slip 2, counting_over_or_under 1 |
| level_6/algebra | 5 | 20.0% | wrong_method 4 |
| level_6/counting_and_probability | 6 | 16.7% | wrong_method 4, arithmetic_slip 1 |
| level_6/geometry | 16 | 6.2% | wrong_method 14, answer_form_or_unboxed 1 |
| level_6/number_theory | 3 | 0.0% | wrong_method 3 |
| level_6/precalculus | 8 | 25.0% | wrong_method 4, arithmetic_slip 1, truncated 1 |
