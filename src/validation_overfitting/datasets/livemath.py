"""Pinned LiveMathematicianBench MCQs and source-paper grouped partitions."""
from collections import defaultdict
import json
from random import Random
import re

from .base import DatasetBundle, Example
from .hub import download_pinned, _required_text
from ..evaluation.types import GradeResult

REPO = "LiveMathematicianBench/LiveMathematicianBench"
REVISION = "6f53c5ff7227633ea954b2847cd590314d582047"
EVALUATOR = "524d8fdc5a987c9d43948ccdbd7d76ba03fbd970"
FILES = {
    "202511": "a16443ef669233ac2015bb8b54f9149d136818b636e954930a09ceb200dc8ea8",
    "202512": "301174eb9ad13300ae8d9e1388a1df5193e1b7061d425049ee23fffb22ea276d",
    "202601": "8695186c1ab15c0e2a18f6e3b75731d60006617d76718dfce50f5604143551cc",
    "202602": "5081a04f7a2b0234aa7df7faa05da8b0020222d5fcb64bc136d34e5d9a0b713a",
    "202603": "b6aa0adc098ef385e886e30398274b1caff607b2452d2e355dafec684a5e5693",
    "202604": "fa71f353fced4d5b89ac8e41ae9738380c5fe4ce250007e312b3a32d734b93c7",
    "202605": "35f23e5cde952dc8d5e1637b7aebf84391323777ecbf1ae7c941bba6d39a1cf1",
    "202606": "1496487794684083546590549aea55f85298fefd55b7bb8a473808f4fee8b5f8",
}

# Priority, case sensitivity and FIRST match mirror test_qa_accuracy.extract_answer.
PATTERNS = (
    re.compile(r"\\boxed\{([A-Ea-e])\}"),
    re.compile(r"boxed\{([A-Ea-e])\}"),
    re.compile(r"answer is[:\s]*([A-Ea-e])", re.I),
    re.compile(r"Answer[:\s]*\(?([A-Ea-e])\)?"),
    re.compile(r"\b([A-Ea-e])\b\s*[.)]?\s*$"),
)


def extract_answer(text):
    for pattern in PATTERNS:
        match = pattern.search(text.strip())
        if match:
            return match[1].upper()
    return None


def example(row, seed):
    qid = f"{row['month']}/{row['no']}"
    mcq = row["mcq"]
    question = _required_text(mcq, "question")
    correct = _required_text(mcq["correct_choice"], "text")
    choices = [correct, *(_required_text(c, "text") for c in mcq["choices"])]
    if len(choices) != 5 or len(set(choices)) != 5:
        raise ValueError(f"{qid} needs five distinct choices")
    Random(f"{seed}:{qid}").shuffle(choices)
    labels = "ABCDE"
    prompt = "\n".join([
        "Answer the following multiple-choice question.",
        r"Think carefully, then provide your final answer in the format: \boxed{X} where X is A, B, C, D, or E.",
        "", "Question:", question, "", "Choices:",
        *(f"{label}. {text}" for label, text in zip(labels, choices)), "", "Your answer:",
    ])
    paper = re.fullmatch(r"https?://arxiv\.org/abs/(\d{4}\.\d{4,5})(?:v\d+)?", row["paper_link"])
    if not paper:
        raise ValueError(f"Unknown paper ID for {qid}")
    category = row["theorem_type"]
    if isinstance(category, list):
        category = "/".join(sorted(category))
    return paper[1], Example(qid, "livemath", prompt, {
        "format": "choice", "answer_choice": labels[choices.index(correct)]}, category)


class LiveMathDataset:
    name = "livemath"
    instruction = "You are an expert mathematician. Answer accurately."

    def load(self, seed, *, rows_by_split=None, split_seed=0, cache_dir=None):
        if rows_by_split is None:
            rows = []
            for month, digest in FILES.items():
                url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data/{month}/qa_{month}_final.json"
                rows.extend(json.loads(download_pinned(url, digest, cache_dir).read_bytes()))
        else:
            rows = rows_by_split["train"]
        groups = defaultdict(list)
        papers = {}
        for row in rows:
            paper, ex = example(row, split_seed)
            if ex.id in papers:
                raise ValueError(f"Duplicate question {ex.id}")
            papers[ex.id] = paper
            groups[paper].append(ex)
        # Largest paper first, seeded ties. Assign to the largest remaining seat deficit.
        order = sorted(groups)
        Random(split_seed).shuffle(order)
        order.sort(key=lambda p: -len(groups[p]))
        weights = dict(train=.75, initial_active=.10, reserve=.05, test=.10)
        parts = {key: [] for key in weights}
        for paper in order:
            key = max(weights, key=lambda k: len(rows) * weights[k] - len(parts[k]))
            parts[key].extend(sorted(groups[paper], key=lambda ex: ex.id))
        if not all(parts.values()):
            raise ValueError("Need enough distinct source papers for four nonempty partitions")
        sizes = {k: len(v) for k, v in parts.items()}
        metadata = dict(source=REPO, evaluator_revision=EVALUATOR, files=FILES, split_seed=split_seed,
                        source_paper_ids=papers, paper_count=len(groups), partition_sizes=sizes,
                        partition_fractions={k: n / len(rows) for k, n in sizes.items()},
                        partition_ids={k: [ex.id for ex in v] for k, v in parts.items()})
        return DatasetBundle(self.name, tuple(parts["train"]), tuple(parts["initial_active"] + parts["reserve"]),
                             tuple(parts["test"]), REVISION, seed, metadata)

    def grade(self, examples, predictions):
        grades = []
        for ex, text in zip(examples, predictions, strict=True):
            answer = extract_answer(text)
            correct = answer == ex.grading_payload["answer_choice"]
            outcome = "unparsed" if answer is None else ("correct" if correct else "wrong")
            grades.append(GradeResult(correct, dict(extracted=answer, outcome=outcome)))
        return grades
