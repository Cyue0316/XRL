# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
from decimal import Decimal, InvalidOperation


def _normalize_num(s: str) -> "str | None":
    """Canonicalize an extracted answer / ground-truth token for comparison.

    Handles the GSM8K format traps documented in the EXP-004a correction: the
    flexible regex leaves thousands separators, trailing zeros after the
    decimal point, and a trailing period (``15,400`` / ``17.00`` / ``5.`` vs
    the integer GT ``15400`` / ``17``), so naive string equality turns
    numerically-correct answers into failures. We canonicalize both sides
    through ``Decimal`` and compare the canonical forms. Non-numeric tokens
    (rare in GSM8K) fall back to the sign + stripped raw string so the
    comparison stays total.

    Returns ``None`` for an empty / non-token input (treated as ``no answer``).
    """
    t = s.strip()
    if not t:
        return None
    negative = t.startswith("-")
    t = t.lstrip("+-")
    if t.startswith("."):  # ".5" -> "0.5"
        t = "0" + t
    t = t.replace(",", "")  # thousands separators: "15,400" -> "15400"
    try:
        d = Decimal(t).normalize()  # normalize() drops trailing zeros: 17.00 -> 17
    except InvalidOperation:
        return ("-" if negative else "") + t or None
    if d != d:  # NaN guard (not reachable from the regex, kept for safety)
        return None
    if d.is_zero():
        d = Decimal("0")  # collapse "-0"
    return ("-" if negative else "") + format(d, "f")


def extract_solution(solution_str, method="strict"):
    assert method in ["strict", "flexible", "flexible_norm"]

    if method == "strict":
        # this also tests the formatting of the model
        solutions = re.findall("#### (\\-?[0-9\\.\\,]+)", solution_str)
        if len(solutions) == 0:
            final_answer = None
        else:
            # take the last solution
            final_answer = solutions[-1].replace(",", "").replace("$", "")
    elif method in ("flexible", "flexible_norm"):
        # flexible_norm shares the flexible extraction (last non-empty number);
        # only the comparison differs (see compute_score).
        answer = re.findall("(\\-?[0-9\\.\\,]+)", solution_str)
        final_answer = None
        if len(answer) == 0:
            # no reward is there is no answer
            pass
        else:
            invalid_str = ["", "."]
            # find the last number that is not '.'
            for final_answer in reversed(answer):
                if final_answer not in invalid_str:
                    break
    return final_answer


def compute_score(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0):
    """The scoring function for GSM8k.

    Reference: Trung, Luong, et al. "Reft: Reasoning with reinforced fine-tuning." Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 2024.

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """
    answer = extract_solution(solution_str=solution_str, method=method)
    if answer is None:
        return 0
    if method == "flexible_norm":
        # normalized-flexible: same extraction as "flexible", but compare
        # canonical numeric forms (drop thousands separators / trailing zeros /
        # trailing period) so format-equivalent answers match the integer GT.
        a, g = _normalize_num(answer), _normalize_num(str(ground_truth))
        if a is None or g is None:
            return format_score
        return score if a == g else format_score
    else:
        if answer == ground_truth:
            return score
        else:
            return format_score
