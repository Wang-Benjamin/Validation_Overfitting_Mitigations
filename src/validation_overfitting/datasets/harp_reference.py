"""Port of HARP's rule-based answer checker, for cross-checking math-verify only.

Run grading never calls this module. It reproduces ``check_one_latex_answer``
from HARP's ``src/eval/latex_answer_check.py`` and the helpers it needs from
``src/eval/parsing_lib.py`` at commit dac2734ff6443bcaf3bbdcb10f13cf21ae9729c2
of https://github.com/aadityasingh/HARP.

Changes from the original:
- bare ``except:`` clauses catch ``Exception`` only;
- ``sympy_parse`` tries sympy's ANTLR LaTeX backend, then its lark backend,
  then ``parse_expr``. The ANTLR backend needs antlr4-python3-runtime 4.11,
  which conflicts with math-verify's 4.13 pin, so in this project's
  environment LaTeX goes through lark (``pip install -e '.[crosscheck]'``);
  lark does not parse every command the ANTLR grammar knows (e.g. ``\\pi``);
- ``parse_expr`` evaluates Python code, so it only receives strings made of
  digits, letters, arithmetic operators, parentheses and dots;
- the ``debug`` pdb hook and the batch/timeout wrappers are omitted; see
  :func:`harp_reference_check` for the timeout.

Original notices:
    Copyright (c) 2024 Aaditya Singh (HARP), MIT License.
    Xwin-Math, Copyright (c) 2023 Xwin-Math Team, MIT License. Written by
    Weiqi Wang, based on ToRA (https://github.com/microsoft/ToRA/blob/main/src/eval/grader.py),
    modified by Ted Moskovitz and Albert Yue.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from __future__ import annotations

from contextlib import contextmanager
from math import isclose
import re
import signal
import threading
from typing import Any, Iterator

from pyparsing import (
    Char,
    Combine,
    Literal,
    OneOrMore,
    Optional,
    SkipTo,
    Suppress,
    Word,
    nested_expr,
    one_of,
    original_text_for,
    nums as NUMS,
)
from sympy import N, simplify
from sympy.parsing.latex import parse_latex
from sympy.parsing.sympy_parser import parse_expr


_PLAIN_EXPRESSION = re.compile(r"[0-9a-z+\-*/^(). ]+")


TEXT_BOX_CMDS = ["\\mbox", "\\textbf", "\\texttt", "\\text", "\\mathrm", "\\mathbf"]


def extract_answer(
    solution: str, extraction_regexes: list[str] | None = None, extract_policy: str = "flex"
) -> str:
    """
    Extract answer from response.

    Try the following in order:
        1. Given a list of possible regexes `split` for the answer format in the solution,
           search for each and take the text in the group. If there are multiple matches,
           use the shortest one
        2. Look for boxed expressions and return the last
        3. (if extract_policy == "flex"), Return the last numerical value
        4. Return None
    """
    if extraction_regexes is not None:
        solution_split_list = []
        for final_answer_format in extraction_regexes:
            if bool(re.search(final_answer_format, solution, flags=re.DOTALL)):
                solution_split_list.append(
                    re.findall(final_answer_format, solution, flags=re.DOTALL)[-1]
                )
    
        shortest = None
        if len(solution_split_list) != 0:
            for ans in solution_split_list:
                if shortest is None or len(ans) < len(shortest):
                    shortest = ans
            return shortest

    boxes = search_for_boxes(solution)
    if len(boxes) != 0:
        return boxes[-1]
    
    if extract_policy == "flex":
        numbers = search_for_numbers(solution)
        if len(numbers) != 0:
            return numbers[-1]

    return None


def remove_prefix_and_suffix(string: str) -> str:
    """
    Remove unnecessary prefixes and suffixes from the input strings
    """
    return string.strip(" \n").rstrip(".").strip(" \n").rstrip(".")


def clean_latex_whitespace(text: str) -> str:
    r"""
    Cleans up the many ways in latex to denote added whitespace

    Specifically, we remove:
    "\ ", "\qquad", "\quad", "~", "\!"
    """
    text = re.sub(r'\\\\', ' ', text)
    text = re.sub(r'\\ ', ' ', text)
    text = re.sub(r'\\;', ' ', text)
    text = re.sub(r'\\qquad', ' ', text)
    text = re.sub(r'\\quad', ' ', text)
    text = re.sub(r'[^\\]~+', ' ', text)
    text = re.sub(r'^~+', ' ', text)
    text = re.sub(r'\\!', '', text)
    return text.strip()


def clean_latex_leftright(text: str) -> str:
    text = re.sub(r'\\left', '', text)
    text = re.sub(r'\\right', '', text)
    return text.strip()


def clean_aesthetic_latex_cmds(text: str) -> str:
    """Clean up some latex commands that are mainly aesthetic"""
    text = extract_content_from_cmds(text, ['\\displaystyle', '\\textstyle'])
    text = re.sub(r'\\textstyle', '', text)
    text = re.sub(r'\\displaystyle', '', text)
    return text


def fix_mixed_fractions(string: str) -> str:
    """Fixes mixed fractions for latex parsing
    By default, parse_latex("1 1/2") would be interpreted as 1*1/2 = 1/2.
    This function adds a `+` sign to get the correct interpretation
    """
    regex = re.compile(r"([0-9]+) +([0-9]+/[0-9]+)")
    string = regex.sub("\\1+\\2", string)

    latex_regex = re.compile(r"([0-9]) *(\\frac)")
    string = latex_regex.sub("\\1+\\2", string)
    return string


def fix_sqrt(string: str) -> str:
    """Fixes missing braces for latex parsing
    Taken from prm800k/grading/math_normalize.py
    """
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[0] != "{" and split[0] != "[":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def string_normalization(string: str) -> str:
    """
    Remove or replace special symbols and convert to lowercase
    """
    string = (
        string
        .replace("\\$", "")
        .replace("$","")
        .replace("\\%", "")
        .replace("%", "")
        .replace("\u00b0", "")
        .replace("^\\circ", "")
        .replace("^{\\circ}", "")
        .replace("\u03c0", "\\pi")
        .replace("{,}", "")
        .replace("\\textstyle", "")
        .lower()
    )
    string = (
        string
        .replace("\\dfrac", "\\frac")
        .replace("\\tfrac", "\\frac")
    )
    string = re.sub(r"\\hspace{.*?}", "", string)
    string = clean_latex_whitespace(string)
    string = clean_latex_leftright(string)
    string = clean_aesthetic_latex_cmds(string)
    string = fix_sqrt(string)
    string = fix_mixed_fractions(string)
    return string


def get_integer_with_comma_regex() -> Combine:
    comma = ","
    not_num = ~Literal(NUMS)
    digit_first = Word(NUMS, max=3)
    digit_others = Word(NUMS, min=3, max=3)
    sign = Optional(Word("+-", exact=1))

    return Combine(sign + digit_first + OneOrMore(comma + digit_others) + not_num)


def remove_commas_from_integers(input: str) -> str:
    number_with_comma = get_integer_with_comma_regex()

    def replace_commas(tokens):
        return tokens[0].replace(",", "")

    number_with_comma.set_parse_action(replace_commas)
    return number_with_comma.transform_string(input)


def search_for_boxes(input: str) -> list[str]:
    element = original_text_for(nested_expr("{", "}"))
    parser = Literal("\\boxed") + element | Literal("\\mbox") + element
    results = parser.search_string(input)
    return [_[1][1:-1] for _ in results]


def search_for_numbers(input: str) -> list[str]:
    integer = Word("-"+NUMS, NUMS)
    fraction = Combine(Word("-"+NUMS, NUMS) + "/" + Word(NUMS))
    decimal = Combine(Optional(Word("-"+NUMS, NUMS)) + "." + Word(NUMS))
    scientific = Combine(Word("-"+NUMS, NUMS) + "e" + Word("-"+NUMS, NUMS))
    latex = Combine(Suppress("$") + SkipTo("$") + Suppress("$"))
    number_with_comma = get_integer_with_comma_regex()

    parser = latex | scientific | fraction | decimal | number_with_comma | integer

    return [_[0] for _ in parser.search_string(input)]


def remove_text_box_only(input: str) -> str:
    tex_expr = one_of(TEXT_BOX_CMDS) + nested_expr("{", "}") + Optional("^" + Char(NUMS))
    return "".join(tex_expr.suppress().transform_string(input))


def extract_content_from_cmds(input_string: str, cmds: list[str]) -> str:
    for cmd in cmds:
        while True:
            start = input_string.find(cmd)
            if start == -1: # cmd type not found
                break
            brace_start = input_string.find("{", start)
            if brace_start == -1: # "{" not found after cmd type
                break
            if not bool(re.fullmatch(r"\s*", input_string[start+len(cmd):brace_start])):
                # print(f"WARNING content between cmd {cmd} and first brace: {input_string[start:brace_start]}")
                break
            brace_count = 0
            for i in range(brace_start, len(input_string)):
                if input_string[i] == "{":
                    brace_count += 1
                elif input_string[i] == "}":
                    brace_count -= 1
                if brace_count == 0: # matching "}" found
                    brace_end = i
                    break
            else: # matching "}" not found
                break
            # remove cmd type but keep the content inside
            input_string = input_string[:start] + input_string[brace_start+1:brace_end] + input_string[brace_end+1:]
    return input_string


def remove_boxes_keep_content(input_string: str) -> str:
    box_types = ["\\box", "\\boxed"] + TEXT_BOX_CMDS
    return extract_content_from_cmds(input_string, box_types)


def remove_equals(input_string: str) -> str:
    if "=" in input_string and len(input_string.split("=")) == 2:
        left, right = input_string.split("=")
        if remove_prefix_and_suffix(right) == "0" and len(remove_prefix_and_suffix(left)) >= 2:
            return left
        else:
            return right
    return input_string


def split_tuple(ans: str) -> list[str] | None:
    """Split a tuple-like string into its components or return None
    
    Based of the implementation in https://github.com/openai/prm800k/blob/main/prm800k/grading/grader.py
    with some more specific sanity checks
    """
    # don't split on commas in integers
    ans = remove_commas_from_integers(ans)
    
    if len(ans) > 2 and ans[0] in "()[]" and ans[-1] in "()[]":
        paren_count = 0
        for i in range(len(ans)):
            if ans[i] in "([":
                paren_count += 1
            elif ans[i] in ")]":
                paren_count -= 1

            if paren_count < 1 and i != len(ans) - 1:
                # Starting and ending parens don't match
                return None
        
            if ans[i] == "," and paren_count > 1:
                # Found comma inside another set of parens,
                # fail and return None out of caution
                return None
            
        return [remove_prefix_and_suffix(elem) for elem in ans[1:-1].split(",")]
    return None


def has_numbers(input_string: str) -> bool:
    """
    Checks if a string contains a number. 
    """
    return any(char.isdigit() for char in input_string)


def has_structure(input_string: str) -> bool:
    """
    Checks if a string contains structured content. 
    """
    STRUCTURE_CHARS = ["(", ")", "[", "]", "\\", "<", ">", ",", "x", "y", "z"]
    return any(c in input_string for c in STRUCTURE_CHARS)


def sympy_parse(input_string: str) -> Any:
    """
    Parsing strings into mathematical expressions using sympy
    """
    for f in [parse_latex, parse_expr]:
        try:
            return f(input_string)
        except Exception:
            pass
    return input_string


def symbolic_equal(a: str, b: str) -> bool | None:
    """
    Check if two strings are symbolic equal. 
    """
    a = sympy_parse(a)
    b = sympy_parse(b)

    try:
        if simplify(a-b) == 0:
            return True
    except Exception:
        pass

    # if a and b are ints, then skip the isclose tolerance check to avoid false positives
    try:
        if isclose(N(a), float(N(a)), rel_tol=1e-9) and isclose(N(b), float(N(b)), rel_tol=1e-9):
            return False
    except Exception:
        pass

    try:
        if isclose(N(a), N(b), rel_tol=1e-4):
            return True
    except Exception:
        pass
    return None


def text2int(textnum: str) -> int:
    """Convert text to number
    
    Copied from https://stackoverflow.com/questions/493174/is-there-a-way-to-convert-number-words-to-integers
    """
    numwords = {}
    units = [
        "zero", "one", "two", "three", "four", "five",
        "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen",
        "sixteen", "seventeen", "eighteen", "nineteen",
    ]

    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

    scales = ["hundred", "thousand", "million", "billion", "trillion"]

    numwords["and"] = (1, 0)
    for idx, word in enumerate(units):
        numwords[word] = (1, idx)
    for idx, word in enumerate(tens):
        numwords[word] = (1, idx * 10)
    for idx, word in enumerate(scales):
        numwords[word] = (10 ** (idx * 3 or 2), 0)

    current = result = 0
    for word in textnum.split():
        if word not in numwords:
          raise Exception("Illegal word: " + word)

        scale, increment = numwords[word]
        current = current * scale + increment
        if scale > 100:
            result += current
            current = 0

    return result + current


def convert_to_int(input_string: str) -> int | None:
    """
    Try to convert a string into int. Return `None` if an error occurs. 
    """
    try:
        if input_string == "none":
            return 0
        int_s = text2int(input_string)
        if int_s:
            return int_s
    except Exception:
        pass

    try:
        float_s = float(input_string)
        int_s = int(float_s)

        # If a floating-point number is converted to an integer that is very close to itself,
        # then we consider it to be an integer.
        if isclose(int_s, float_s, rel_tol=1e-9):
            return int_s
        return None
    except Exception:
        return None


def convert_to_float(input_string: str) -> float | None:
    """
    Try to convert a string into float. Return `None` if an error occurs. 
    """
    try:
        float_s = float(input_string)
        return float_s
    except Exception:
        return None


def numerical_equal(a: str, b: str) -> bool | None:
    """
    Check if two strings are numerical equal. 
    """
    a_int = convert_to_int(a)
    b_int = convert_to_int(b)

    if a_int is not None and b_int is not None:
        return a_int == b_int

    a_float = convert_to_float(a)
    b_float = convert_to_float(b)

    if a_float is not None and b_float is not None:
        return isclose(a_float, b_float, rel_tol=1e-3)

    return None


def literal_check(model_generated_answer: str, ground_truth: str) -> bool:
    """
    Check if two strings are the same character by character
    """
    model_remove = model_generated_answer.replace(",", " ").replace(" ", "")
    gt_remove = ground_truth.replace(",", " ").replace(" ", "")

    if model_remove == gt_remove:
        return True

    if not has_numbers(model_generated_answer) and not has_numbers(ground_truth):
        model_generated_answer = model_remove.strip("[]() ")
        ground_truth = gt_remove.strip("[]() ")
        if model_generated_answer == ground_truth:
            return True

    return False


def number_check(model_generated_answer: str, ground_truth: str) -> bool | None:
    """
    Check if two strings have the same mathematical meaning. 
    """
    if "," in model_generated_answer or "," in ground_truth:
        return None

    model_generated_answer = remove_prefix_and_suffix(remove_equals(model_generated_answer))
    ground_truth = remove_prefix_and_suffix(remove_equals(ground_truth))

    numerical_equal_result = numerical_equal(model_generated_answer, ground_truth)
    if numerical_equal_result is not None:
        return numerical_equal_result

    symbolic_equal_result = symbolic_equal(model_generated_answer, ground_truth)

    if symbolic_equal_result is not None:
        return symbolic_equal_result

    return None


def clean_answer(string: str) -> str:
    string = string_normalization(string)
    string = remove_prefix_and_suffix(string)
    return string


def clean_answer_number(answer_part: str) -> str:
    answer_part = string_normalization(answer_part)
    answer_part = remove_text_box_only(answer_part)
    answer_part = remove_boxes_keep_content(answer_part)
    answer_part = remove_prefix_and_suffix(answer_part)
    return answer_part


EXTRACT_RE_PATTERNS = [
    ".* final answer is (.*)",
    "final answer is: (.*)",
    "answer is (.*)",
    "answer is: (.*)",
    r"\*\*Answer:\s+\\\((.*)\\\).*\*\*",
    r"\*\*Answer:\*\*\s+\\\((.*)\\\).*",
    r"Answer:\s+\\\((.*)\\\).*",
    r"\*\*Answer:\s+\\\[(.*)\\\].*\*\*",
    r"\*\*Answer:\*\*\s+\\\[(.*)\\\].*",
    r"Answer:\s+\\\[(.*)\\\].*",
    r"\*\*Answer:\s+(.*)\*\*",
    r"\*\*Answer:\*\*\s+(.*)",
    r"Answer:\s+(.*)",
]


def check_one_latex_answer(
    model_ans: str | None,
    gt: str,
    extract_policy: str = "flex",
    eval_policy: str = "aggressive",
) -> dict[str, Any]:
    """Compare answer extracted from model generation with ground-truth answer

    In practice, this function sometimes stalls on a query when run in a notebook, and
    requires a number of keyboard interrupts to keep going. It seems like complicated
    (or simply large) expressions can cause the latex parser to hang. We found it useful
    to add a timeout to the answer checker, failing if it worked for more than say 10s.

    Args:
        - model_ans: Model generated answer. Usually this is the full model generated text
        - gt: Ground truth answer. This should already for extracted from the solution text,
            e.g. `extract_answer(soln, extract_policy="strict")` was called
        - extract_policy: Policy for extraction, from ["flex", "none"]. This is an argument
            from the original code we ported over, and in practice is set to "flex". I added
            a new option "none" for cases where we have post-extraction model answers, and
            therefore can skip the first step.
        - eval_policy: Policy for answer checking. Again, from the original code.
            In practice, I've never changed from the default
    """
    out = {
        "generated_text": model_ans,
        "answer": gt,
    }

    # Step 1: Extract answer from response
    if model_ans is not None and extract_policy != "none":
        model_ans = extract_answer(
            model_ans, EXTRACT_RE_PATTERNS, extract_policy=extract_policy
        )
    
    out["answer"] = gt
    out["is_literal_correct"] = False
    
    if model_ans is None:
        out["predict"] = None
        out["is_correct"] = False
        return out
    
    # Step 2: Remove boxes and perform literal check
    # We don't remove text via `remove_text_box_only` because some answer are only text
    # e.g. otherwise we have \boxed{\text{(E)}} -> <empty str>
    # Compare strings character by character after simple processing including remove $%.
    # First we remove the boxes in the string but keeps the content
    # \boxed{\frac{13}{4}} --> \frac{13}{4}
    model_ans_norm = clean_answer(model_ans)
    model_ans_norm_wo_boxes = remove_boxes_keep_content(model_ans_norm)
    gt_norm = clean_answer(gt)
    gt_norm_wo_boxes = remove_boxes_keep_content(gt_norm)

    literal_check_result = literal_check(
        remove_prefix_and_suffix(model_ans_norm_wo_boxes),
        remove_prefix_and_suffix(gt_norm_wo_boxes)
    )
    if literal_check_result:
        out["predict"] = remove_prefix_and_suffix(model_ans_norm_wo_boxes)
        out["is_correct"] = literal_check_result
        out["is_literal_correct"] = literal_check_result
        return out

    # Step 3: Attempt to parse -- single
    # Treat a string as a single number/extract a single number from a string and then compare. 
    # 
    # If we can accept a few mistakes, we try to extract numbers from the answers and compare them
    if eval_policy == "aggressive":
        # We want to use raw model_ans to keep the $$
        # $13$ meters --> $13$ --> 13
        model_ans_num_lst = search_for_numbers(model_ans)

        # We want the original answer has $$
        # This way we are able to consider the answer as a whole
        # We don't want \frac{13}{4} --> [13, 4] to be considered as 2 numbers
        if gt[0] != "$" or gt[-1] != "$":
            gt_num_lst = search_for_numbers("$" + gt + "$")
        else:
            gt_num_lst = search_for_numbers(gt)

        # We want to judge only those answers that contain only one number that represents the full
        # meaning of the original string. If the string still has LaTeX components or variables 
        # in addition to this number, then we believe that this number may not represent the meaning 
        # of the answer.
        # Here we must be really really careful.
        # x \\leq -5 vs. x \\geq -5
        # (-\\infty, 5) vs. (5, +\\infty)
        # TODO: We may have better methods to check if the numbers are simple enough
        if (
            len(model_ans_num_lst) == 1 and len(gt_num_lst) == 1 and
            not has_structure(model_ans.replace(model_ans_num_lst[0], "")) and
            not has_structure(gt.replace(gt_num_lst[0], ""))
        ):
            model_num = clean_answer_number(model_ans_num_lst[0])
            gt_num = clean_answer_number(gt_num_lst[0])
            parse_result = number_check(model_num, gt_num)

            # As an additional method of judgment, even if it returns False we can't say that 
            # the answer is wrong, it could be caused by an unreasonable extraction of numbers
            if parse_result:
                out["predict"] = model_num
                out["is_correct"] = True
                return out
    
    # Step 4: Check if answer is ordered tuple and attempt parse and compare each elem
    # We added this to the original Xwin code
    # If the answer looks like a tuple, split by commas and evaluate each part separately
    # TODO: can we use similar logic for unordered tuples? Might not have wrapping parens
    model_ans_elems = split_tuple(model_ans_norm)
    gt_elems = split_tuple(gt_norm)
    if model_ans_elems is not None and gt_elems is not None and len(model_ans_elems) == len(gt_elems):
        # If we found two elements, make sure the answer use the same parentheses/brackets.
        # This is relevant if the answer is an interval. 
        if len(model_ans_elems) != 2 or (model_ans_norm[0] == gt_norm[0] and model_ans_norm[-1] == gt_norm[-1]):
            is_correct = True
            for model_elem, gt_elem in zip(model_ans_elems, gt_elems):
                model_num = clean_answer_number(model_elem)
                gt_num = clean_answer_number(gt_elem)
                if not number_check(model_num, gt_num):
                    is_correct = False
                    break
            if is_correct:
                out["predict"] = model_ans_elems
                out["is_correct"] = True
                return out

    # Step 5: Try parsing and comparing again, this time to the whole string
    parse_result = number_check(model_ans_norm_wo_boxes, gt_norm_wo_boxes)
    out["predict"] = model_ans_norm
    if parse_result:
        out["is_correct"] = True
        return out

    # If none of the above ways can determine whether the answer is correct or incorrect,
    # then return incorrect
    out["is_correct"] = False
    return out


class _CheckTimeout(Exception):
    pass


@contextmanager
def _time_limit(seconds: int) -> Iterator[None]:
    # SIGALRM works only on the main thread of a Unix process; elsewhere the
    # check runs without a limit, as math-verify does.
    if seconds <= 0 or not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        yield
        return

    def _raise(signum: int, frame: Any) -> None:
        raise _CheckTimeout

    previous = signal.signal(signal.SIGALRM, _raise)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def harp_reference_check(prediction: str | None, answer: str, *, timeout_seconds: int = 10) -> dict[str, Any]:
    """Grade ``prediction`` against a HARP ``answer`` field with HARP's own rules.

    Returns ``check_one_latex_answer``'s result; ``is_correct`` is the verdict.
    A check that exceeds ``timeout_seconds`` counts as incorrect and sets
    ``timed_out``, as HARP's evaluation does.
    """

    try:
        with _time_limit(timeout_seconds):
            return {**check_one_latex_answer(prediction, answer), "timed_out": False}
    except _CheckTimeout:
        return {
            "generated_text": prediction,
            "answer": answer,
            "predict": None,
            "is_correct": False,
            "is_literal_correct": False,
            "timed_out": True,
        }
