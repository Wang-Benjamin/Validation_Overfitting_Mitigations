# Mitigating Validation Overfitting in Self-Evolving Agents

## Research overview

Self-evolving agents iteratively improve their performance by learning reusable
skills from experience. However, repeatedly using the same validation set to
select skill updates can lead to **validation overfitting**: improvements on
validation questions may not translate into better performance on unseen tasks.

Our research investigates how repeated validation reuse affects generalization
and explores validation-set transformation strategies that can make skill
selection more reliable without updating the underlying model weights.

## Baseline framework and workflow

We build on [SkillOpt](https://github.com/microsoft/SkillOpt)
([paper](https://arxiv.org/abs/2605.23904)), a framework for optimizing reusable,
text-based skills for frozen language models. The baseline uses a fixed
validation set to decide whether to retain proposed skill updates; a candidate
is accepted only if its validation accuracy strictly improves.

1. **Initialize:** Evaluate the target model with an empty skill document.
2. **Generate experience:** Solve training problems using the current skill.
3. **Optimize:** Reflect on training outcomes, aggregate feedback, and propose
   edits to the skill document.
4. **Validate:** Compare the candidate with the incumbent skill on the same
   validation questions, accepting updates according to the selection rule.
5. **Evaluate and repeat:** Measure retained-skill performance on an independent
   test set and continue the optimization loop.

Test results are used only for analysis, never for generating or accepting
skill updates. Our main metrics are training, validation, and test accuracy,
the gap between validation and test gains, and false-acceptance rate (the
proportion of measured accepted changes that fail to improve test accuracy).

## Proposed mitigations

We propose four strategies to reduce dependence on a repeatedly reused
validation set:

| Strategy | High-level idea |
| --- | --- |
| Validation set partitioning | Divide the validation pool into disjoint subsets and use different subsets at different stages of optimization. |
| Validation subset rotation | Resample the active validation subset each epoch to diversify the questions used for selection. |
| Partial refresh | Replace a portion of the active validation set with unused reserve questions when validation progress stagnates. |
| Multi-holdout ensemble | Evaluate candidates on multiple disjoint holdouts and require improvement on a majority of them, together with an increase in overall validation accuracy. |

Whenever the validation questions change, the incumbent is rescored so that
both skills are compared on the same active set, rather than comparing scores
across different sets. The goal is to select improvements that generalize, rather
than merely maximize a particular validation score.

## Datasets and models

Our primary experiments focus on mathematical reasoning tasks with
automatically verifiable answers.

| Dataset | Description |
| --- | --- |
| [HARP](https://github.com/aadityasingh/HARP) | Competition mathematics problems with expression and multiple-choice answers. |
| [LiveMath (LiveMathematicianBench)](https://huggingface.co/datasets/LiveMathematicianBench/LiveMathematicianBench) | Research-level mathematical reasoning questions derived from recent mathematical papers. |


Our main model is **Qwen3-4B**, with thinking mode disabled, serving as both
the target model and the skill optimizer. Its weights remain frozen throughout
skill optimization. The repository also includes configurations for other
models and upstream-aligned SkillOpt experiments with alternative optimizers.
