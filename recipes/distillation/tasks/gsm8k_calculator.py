# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GSM8K with a calculator: grade-school math word problems, one arithmetic tool.

Training questions come from GSM8K's train split and evaluation questions from
a fixed sample of its test split. The ``calculate`` tool evaluates one
arithmetic expression (numbers, ``+ - * / // % **`` and parentheses); anything
else comes back as an error message so the agent can recover. The judge
compares the final reply with the reference's ``#### <number>`` answer.
"""

from __future__ import annotations

import ast
import dataclasses
import math
import operator
import random

DATASET = "openai/gsm8k"
CONFIG = "main"
# Pinned so the evaluation sample stays reproducible.
REVISION = "740312add88f781978c0658806c59bc2815b9866"
# Larger powers are refused so one call cannot stall the run.
MAX_EXPONENT = 100

SYSTEM = (
    "Solve the math word problem. Use the calculate tool for arithmetic. "
    "When you are done, reply with the final numeric answer."
)
JUDGE_PROMPT = """Given a ground truth answer and a response, determine if the response's final answer equals the ground truth.

Question:
```
{question}
```

Ground truth answer:
```
{answer}
```

Response:
```
{response}
```

Respond either "yes" or "no" only. Ignore units, commas and formatting; if the response gives no final answer or a different number, respond with "no".
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate an arithmetic expression with + - * / // % ** and parentheses.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    }
]

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


@dataclasses.dataclass(frozen=True)
class Question:
    idx: int
    question: str
    answer: str


@dataclasses.dataclass(frozen=True)
class Gsm8kProblems:
    train: list[Question]
    eval: list[Question]


def final_answer(solution: str) -> str:
    """The number after ``####`` in a GSM8K reference solution."""
    return solution.rsplit("####", 1)[-1].strip().replace(",", "")


def _evaluate(node: ast.AST) -> float | int:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError(f"exponent {right} is larger than {MAX_EXPONENT}")
        return _BINARY[type(node.op)](left, right)
    raise ValueError(f"unsupported expression element {type(node).__name__}")


def calculate(expression: str) -> str:
    """The value of one arithmetic expression, as text."""
    value = _evaluate(ast.parse(expression.replace(",", "").strip(), mode="eval").body)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("the result is not a finite number")
        if value.is_integer():
            return str(int(value))
        return f"{value:.10g}"
    return str(value)


class Gsm8kCalculatorTask:
    name = "gsm8k-calculator"
    tools = TOOLS

    def load(self, *, seed: int, n_eval: int) -> Gsm8kProblems:
        from datasets import load_dataset

        def questions(split: str) -> list[Question]:
            rows = load_dataset(DATASET, CONFIG, split=split, revision=REVISION)
            return [Question(i, str(r["question"]), final_answer(str(r["answer"]))) for i, r in enumerate(rows)]

        train, test = questions("train"), questions("test")
        random.Random(seed).shuffle(train)
        random.Random(seed).shuffle(test)
        return Gsm8kProblems(train=train, eval=test[:n_eval])

    def user_message(self, problem: Question) -> str:
        return f"{SYSTEM}\n\nQuestion: {problem.question}"

    def call_tool(self, name: str, arguments: dict) -> str:
        """Run one tool call; errors come back as text so the agent can recover."""
        try:
            if name != "calculate":
                raise ValueError(f"Unknown tool: {name}")
            if "expression" not in arguments:
                raise ValueError("calculate requires the argument 'expression'")
            return calculate(str(arguments["expression"]))
        except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
            return f"Error: {exc}"

    def judge_prompt(self, problem: Question, response: str) -> str:
        return JUDGE_PROMPT.format(question=problem.question, answer=problem.answer, response=response)

    def judge_verdict(self, text: str) -> float:
        return float("yes" in text.lower())
