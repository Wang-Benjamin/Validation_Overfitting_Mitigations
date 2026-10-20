"""Instruction strings for the solver, the feedback summarizer and the skill proposer.

The answer-format instruction of each dataset lives with the dataset.
"""

from __future__ import annotations


_SOLVER_INSTRUCTIONS = (
    "Solve the task using the current reusable skill document. The task is the "
    "first input. Do not request or assume access to grader tests, reference "
    "answers, or feedback before producing your answer. Work through the "
    "problem step by step in the reasoning field, then put only the final "
    "answer in the answer field, following the domain's output instructions."
)


_SUMMARY_INSTRUCTIONS = (
    "Analyze only TRAINING feedback. A record with correct=false is an error; "
    "correct=true is context, not an error. Read every character of the chunk, "
    "including fragments of split records. Write a compact error ledger, not a "
    "description of the domain or a paraphrase of a skill document. For each "
    "failure mode give: number of supporting errors in the records you have "
    "seen, 1-2 record_index or example_id values, the observable wrong step "
    "or answer, a plausible cause (mark uncertainty), and a reusable "
    "trigger -> action -> verification rule. Distinguish a missing final answer "
    "from a wrong mathematical result. Do not claim recurrence from one case, "
    "invent counts, or copy task-specific answers into a rule. Merge overlapping "
    "modes and retain the strongest at most eight. If there are no errors, say "
    "so. Keep the ledger under max_summary_chars characters."
)


# Sent in place of a feedback chunk when an updated memory is over the limit.
_SUMMARY_COMPRESSION_REQUEST = (
    "[No new feedback. The memory above is {length} characters, over the limit "
    "of {limit}. Rewrite it in at most {limit} characters. Keep error counts, "
    "supporting record IDs, observable failure, and trigger/action/check rules "
    "for the strongest modes; drop generic commentary first.]"
)
_MAX_SUMMARY_COMPRESSIONS = 2


# Small models tend to copy an earlier candidate shown in the prompt verbatim.
# After such a duplicate, the earlier candidates are hidden and replaced by this note.
_DUPLICATE_RETRY_NOTE = (
    "[Your previous attempt repeated the incumbent or a previously evaluated "
    "candidate, or only deleted/rephrased its text. The earlier candidates are hidden "
    "from this attempt. Add a genuinely new trigger/action/check procedure "
    "grounded in the assigned training error.]"
)


# Sent in place of earlier candidates after a candidate that was too short.
_SHORT_RETRY_NOTE = (
    "[Your previous attempt was only {length} characters, too short to be a complete "
    "skill document. Write a complete replacement skill document of at least "
    "{minimum} characters.]"
)

_EMPTY_RETRY_NOTE = (
    "[Your previous response did not contain a usable skill document. Write the "
    "replacement Markdown document directly, starting with '# Reusable skill'. "
    "Do not echo input fields or field markers. Include the Error-driven correction section.]"
)

_TRUNCATED_RETRY_NOTE = (
    "[Your previous response reached the output token limit. Write a shorter "
    "complete Markdown skill. Keep only useful incumbent procedures and one "
    "focused Error-driven correction rule. Do not solve or copy the examples.]"
)

_UNFOCUSED_RETRY_NOTE = (
    "[The previous skill had no Error-driven correction section with a "
    "recognizable WHEN/IF trigger and a concrete CHECK/VERIFY step. Rewrite "
    "the full skill with such a section grounded in the assigned training error.]"
)

_PROPOSAL_INSTRUCTIONS = (
    "Write one complete replacement skill document for future tasks in this "
    "domain. Use only the incumbent skill and TRAINING summary/evidence. "
    "First inspect the example named by focus_error_id in training_evidence. "
    "Infer a generalizable failure mechanism; the grader symptom alone is not "
    "a root cause. Check the summary for other support and do not call a "
    "single example a recurring error. Preserve useful incumbent procedures. "
    "Add a short 'Error-driven correction' section with at least one specific "
    "WHEN (recognizable trigger) -> DO (concrete operation) -> CHECK (decisive "
    "verification) rule. A generic instruction to be careful, check work, or "
    "know algebra is insufficient. Each candidate should address a different "
    "failure pattern or use a materially different corrective procedure. "
    "Do not reproduce task text, reference answers, record IDs, or a broad "
    "survey of the domain. If the dossier has no errors, label the new rule "
    "as an unverified hypothesis. Return only the complete skill document."
    " Keep the full document under 1,200 words and finish after its last rule."
)


# Map-reduce summary: chunk summaries use _SUMMARY_INSTRUCTIONS with an empty
# previous memory; this instruction merges them.
_MERGE_INSTRUCTIONS = (
    "Merge error ledgers from disjoint TRAINING chunks. Keep at most eight "
    "specific failure modes. For matching modes, sum their supporting error "
    "counts and retain 1-2 real record IDs; for unrelated modes, keep them "
    "separate. Each mode must retain an observable mistake, a plausible cause "
    "marked as uncertain when needed, and a trigger -> action -> verification "
    "rule. Prefer well-supported, transferable corrections. Do not turn the "
    "ledger into generic domain advice, invent evidence, or copy reference "
    "answers. Keep it under max_summary_chars characters."
)
