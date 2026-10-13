"""Instruction strings for the solver, the feedback summarizer and the skill proposer.

The answer-format instruction of each dataset lives with the dataset.
"""

from __future__ import annotations


_SOLVER_INSTRUCTIONS = (
    "Solve the task using the current reusable skill document. The task is the "
    "first input. Do not request or assume access to grader tests, reference "
    "answers, or feedback before producing your answer. Follow the domain's "
    "output instructions."
)


_SUMMARY_INSTRUCTIONS = (
    "Update a compact memory of patterns in TRAINING feedback. Read every "
    "character of this feedback chunk, including any continuation of a split "
    "record. Preserve concrete, generalizable lessons and failure modes; do not "
    "memorize reference answers or copy examples into the skill. The next chunk "
    "will receive only your updated memory. Keep it concise: the updated memory "
    "must be at most max_summary_chars characters, so merge overlapping lessons "
    "and drop the least useful ones instead of only appending."
)


# Sent in place of a feedback chunk when an updated memory is over the limit.
_SUMMARY_COMPRESSION_REQUEST = (
    "[No new feedback. The memory above is {length} characters, over the limit "
    "of {limit}. Rewrite it in at most {limit} characters: merge overlapping "
    "lessons, keep the most general and most frequent ones, and drop the rest.]"
)
_MAX_SUMMARY_COMPRESSIONS = 2


# Small models tend to copy an earlier candidate shown in the prompt verbatim.
# After such a duplicate, the earlier candidates are hidden and replaced by this note.
_DUPLICATE_RETRY_NOTE = (
    "[Your previous attempt repeated an earlier candidate word for word. The "
    "earlier candidates are hidden from this attempt. Write a new skill document "
    "that takes a clearly different approach: different emphasis, structure, or methods.]"
)


# Sent in place of earlier candidates after a candidate that was too short.
_SHORT_RETRY_NOTE = (
    "[Your previous attempt was only {length} characters, too short to be a complete "
    "skill document. Write a complete replacement skill document of at least "
    "{minimum} characters.]"
)

_PROPOSAL_INSTRUCTIONS = (
    "Write one complete replacement skill document for future tasks in this "
    "domain. Use only the current skill and summarized TRAINING feedback. "
    "Include transferable methods and checks, not task-specific answers. "
    "Produce a distinct candidate for the requested candidate number. "
    "Return only the complete replacement skill document."
)


# Map-reduce summary: chunk summaries use _SUMMARY_INSTRUCTIONS with an empty
# previous memory; this instruction merges them.
_MERGE_INSTRUCTIONS = (
    "Merge partial memories of TRAINING feedback into one compact memory. Each "
    "partial memory summarizes a different part of the same training feedback. "
    "Keep every concrete, generalizable lesson and failure mode; combine lessons "
    "that say the same thing, keeping the most specific wording, and favor "
    "lessons that recur across partial memories. Do not memorize reference "
    "answers or copy examples into the skill. The merged memory must be at most "
    "max_summary_chars characters, so drop the least useful lessons instead of "
    "exceeding it."
)
