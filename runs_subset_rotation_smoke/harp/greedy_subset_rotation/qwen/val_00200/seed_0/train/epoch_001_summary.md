# Training error table

- Training answers: 50 (25 correct, 25 wrong; accuracy 50.0%)
- Answers without \boxed{}: 2.0%
- Probably truncated (no \boxed{} and at least 10000 characters): 0.0%
- Wrong answers without a valid tag: 0

## Errors by type

| error type | count | share of errors | targeted |
|---|---|---|---|
| wrong_method | 13 | 52.0% | yes |
| arithmetic_slip | 10 | 40.0% | yes |
| counting_over_or_under | 1 | 4.0% | yes |
| misread_question | 1 | 4.0% | yes |

## Example causes

- wrong_method (harp/2020/AMC_10A/9): The model incorrectly assumes that the least common multiple of 7 and 11 is the number of sections, but the correct approach is to find the smallest N such that 7N = 11N when considering the same number of adults and children, which requires solving 7N = 11N for the number of sections.
- wrong_method (harp/2024/AMC_8/19): The model incorrectly assumes that the maximum number of red low-top pairs is 6, but there are only 5 low-top pairs in total, so the maximum number of red low-top pairs is actually 5.
- wrong_method (harp/2019/AMC_12A/21): The model incorrectly assumes that the product of the two sums is the sum of the squares of the magnitudes of the individual terms, which is not a valid mathematical step.
- arithmetic_slip (harp/1991/AHSME/6): The model incorrectly simplifies $x^{7/8}$ as $x^{7/8}$ instead of recognizing it as $\sqrt[8]{x^7}$.
- arithmetic_slip (harp/1996/AHSME/24): The model incorrectly calculated the sum of the first 49 blocks as 2420 instead of 2401, leading to an incorrect final answer of 2420 when the correct answer is 2419.
- arithmetic_slip (harp/2011/AMC_10B/16): The model incorrectly calculated the probability as $\frac{\sqrt{2} - 1}{4}$ instead of the correct $\frac{\sqrt{2} - 1}{2}$.
- counting_over_or_under (harp/2014/AMC_8/25): The model calculated 136 semicircles instead of 132, leading to an incorrect total distance.
- misread_question (harp/1959/AHSME/42): The model incorrectly identifies statement (1) as true when it should be false, and statement (3) as false when it should be true, indicating a misread or misunderstanding of the problem requirements.

## Accuracy and errors by level and subject

| category | answers | accuracy | errors by type |
|---|---|---|---|
| level_1/algebra | 1 | 100.0% |  |
| level_1/counting_and_probability | 1 | 0.0% | wrong_method 1 |
| level_1/number_theory | 1 | 0.0% | arithmetic_slip 1 |
| level_2/algebra | 2 | 100.0% |  |
| level_2/counting_and_probability | 3 | 33.3% | wrong_method 1, arithmetic_slip 1 |
| level_2/geometry | 7 | 85.7% | counting_over_or_under 1 |
| level_2/number_theory | 2 | 0.0% | wrong_method 1, arithmetic_slip 1 |
| level_2/prealgebra | 5 | 80.0% | arithmetic_slip 1 |
| level_3/algebra | 3 | 66.7% | arithmetic_slip 1 |
| level_3/counting_and_probability | 1 | 0.0% | wrong_method 1 |
| level_3/geometry | 2 | 100.0% |  |
| level_3/number_theory | 4 | 75.0% | wrong_method 1 |
| level_3/precalculus | 2 | 0.0% | wrong_method 2 |
| level_4/algebra | 5 | 60.0% | wrong_method 1, arithmetic_slip 1 |
| level_4/counting_and_probability | 2 | 50.0% | wrong_method 1 |
| level_4/geometry | 1 | 0.0% | arithmetic_slip 1 |
| level_4/number_theory | 2 | 0.0% | arithmetic_slip 1, misread_question 1 |
| level_4/precalculus | 1 | 0.0% | wrong_method 1 |
| level_5/algebra | 1 | 0.0% | wrong_method 1 |
| level_5/geometry | 1 | 0.0% | arithmetic_slip 1 |
| level_5/precalculus | 1 | 0.0% | wrong_method 1 |
| level_6/counting_and_probability | 1 | 0.0% | wrong_method 1 |
| level_6/precalculus | 1 | 0.0% | arithmetic_slip 1 |
