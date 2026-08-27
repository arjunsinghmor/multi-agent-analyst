"""
The part that makes this a portfolio piece rather than a demo.

Runs both pipelines over a set of questions with known answers, and reports
where the multi-agent version actually wins.

    python evaluate.py --cases cases.json --n 3
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import agents
import llm
import orchestrator
from sandbox import describe_dataset, run_python

BASELINE_SYSTEM = """You are a data analyst. Answer the user's question using \
the run_python tool, then give your findings with the numbers that support them."""

GRADER_SYSTEM = """You grade a data analysis against a known-correct answer.

Reply with JSON only:
{"correct": true|false,
 "hallucinated_numbers": ["any figure stated in the analysis that is wrong or \
unsupported"],
 "note": "one sentence"}

Mark correct only if the analysis reaches the same substantive conclusion as \
the reference. Wording may differ; the numbers may not. Rounding is fine, a \
different value is not. An analysis that correctly says the data cannot answer \
the question, when the reference says the same, is correct."""


def baseline(csv_path: str, question: str, out_dir: Path) -> str:
    """Single agent, same tools. This is what you have to beat."""
    run = llm.call(
        role="baseline",
        model=llm.ANALYST_MODEL,
        system=BASELINE_SYSTEM,
        prompt=f"{question}\n\nDataset:\n{describe_dataset(csv_path)}",
        tools=[agents.RUN_PYTHON_TOOL],
        tool_impls={
            "run_python": lambda a: run_python(
                a["code"], csv_path, out_dir
            ).as_tool_result()
        },
    )
    return run.text


def grade(question: str, reference: str, answer: str) -> dict:
    return llm.call_json(
        role="grader",
        model=llm.CRITIC_MODEL,
        system=GRADER_SYSTEM,
        prompt=(
            f"Question: {question}\n\n"
            f"Reference answer: {reference}\n\n"
            f"--- ANALYSIS TO GRADE ---\n{answer}"
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="cases.json")
    ap.add_argument("--n", type=int, default=3,
                    help="repeats per case — these pipelines are noisy, "
                         "one run per case tells you nothing")
    ap.add_argument("--out", default="runs/eval")
    args = ap.parse_args()

    cases = json.loads(Path(args.cases).read_text())
    out = Path(args.out)
    rows = []

    for case in cases:
        for trial in range(args.n):
            for arm in ("baseline", "multiagent"):
                wd = out / case["id"] / f"{arm}-{trial}"
                t0 = time.time()
                if arm == "baseline":
                    answer = baseline(case["csv"], case["question"], wd)
                else:
                    answer = orchestrator.analyze(
                        case["csv"], case["question"], wd
                    ).report
                elapsed = time.time() - t0
                g = grade(case["question"], case["answer"], answer)
                rows.append({
                    "case": case["id"], "arm": arm, "trial": trial,
                    "correct": g["correct"],
                    "hallucinations": len(g["hallucinated_numbers"]),
                    "seconds": round(elapsed, 1),
                    "note": g["note"],
                })
                print(f"{case['id']:20} {arm:11} "
                      f"{'PASS' if g['correct'] else 'FAIL'} "
                      f"({g['note']})")

    (out / "rows.json").write_text(json.dumps(rows, indent=2))

    print("\narm         accuracy  halluc/run  median s")
    for arm in ("baseline", "multiagent"):
        r = [x for x in rows if x["arm"] == arm]
        acc = sum(x["correct"] for x in r) / len(r)
        hal = statistics.mean(x["hallucinations"] for x in r)
        sec = statistics.median(x["seconds"] for x in r)
        print(f"{arm:11} {acc:8.0%} {hal:11.2f} {sec:9.1f}")


if __name__ == "__main__":
    main()