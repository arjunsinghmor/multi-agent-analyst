"""
Plan -> fan out analysts in parallel -> critique each -> synthesize.

    python orchestrator.py data/sales.csv "Which region grew fastest in 2024?"
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import agents
import llm
from sandbox import describe_dataset, run_python

MAX_PARALLEL = 4


@dataclass
class Result:
    question: str
    report: str
    reviewed: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0


def _python_tool(csv_path: str, workdir: Path):
    """Bind the sandbox to one dataset + output dir, as a tool impl."""
    def impl(args: dict) -> str:
        return run_python(args["code"], csv_path, workdir).as_tool_result()
    return impl


def analyze(csv_path: str, question: str, out_dir: Path) -> Result:
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    logs = out_dir / "logs"
    schema = describe_dataset(csv_path)
    total = llm.Usage()

    # 1. Plan. No data access — schema only.
    plan = llm.call_json(
        role="planner",
        model=llm.PLANNER_MODEL,
        system=agents.PLANNER_SYSTEM,
        prompt=agents.planner_prompt(question, schema),
        log_dir=logs,
    )
    tasks = plan["tasks"]
    print(f"planner: {len(tasks)} tasks", file=sys.stderr)

    # 2. Analysts, in parallel. Each gets its own workdir so their charts
    #    and any temp files can't collide.
    def analyst(task: dict) -> llm.AgentRun:
        wd = out_dir / "work" / task["id"]
        return llm.call(
            role=f"analyst-{task['id']}",
            model=llm.ANALYST_MODEL,
            system=agents.ANALYST_SYSTEM,
            prompt=agents.analyst_prompt(task, schema),
            tools=[agents.RUN_PYTHON_TOOL],
            tool_impls={"run_python": _python_tool(csv_path, wd)},
            log_dir=logs,
        )

    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        findings = list(pool.map(analyst, tasks))

    # 3. Critics, also in parallel. Separate workdir so the critic re-runs
    #    the code from scratch rather than picking up the analyst's leftovers.
    def critic(pair) -> dict:
        task, run = pair
        wd = out_dir / "work" / f"{task['id']}-review"
        try:
            review = llm.call_json(
                role=f"critic-{task['id']}",
                model=llm.CRITIC_MODEL,
                system=agents.CRITIC_SYSTEM,
                prompt=agents.critic_prompt(task, run.text, schema),
                tools=[agents.RUN_PYTHON_TOOL],
                tool_impls={"run_python": _python_tool(csv_path, wd)},
                log_dir=logs,
            )
        except json.JSONDecodeError:
            # Don't let a malformed review silently promote a finding.
            review = {
                "verdict": "qualified", "reproduced": False,
                "issues": [{"severity": "high",
                            "detail": "critic output was unparseable"}],
                "corrected_finding": None,
            }
        return {"task": task, "finding": run.text, "review": review}

    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        reviewed = list(pool.map(critic, zip(tasks, findings)))

    for r in reviewed:
        print(f"  {r['task']['id']}: {r['review']['verdict']}", file=sys.stderr)

    # 4. Synthesize, bound by the verdicts.
    synth = llm.call(
        role="synthesizer",
        model=llm.SYNTH_MODEL,
        system=agents.SYNTH_SYSTEM,
        prompt=agents.synth_prompt(question, reviewed),
        log_dir=logs,
    )

    # NOTE: this undercounts — call_json throws away its AgentRun, so planner
    # and critic tokens aren't included. Fix this before you report cost
    # numbers in your README; it's most of the critic's expense.
    for run in [*findings, synth]:
        total.add(run.usage)

    result = Result(
        question=question,
        report=synth.text,
        reviewed=reviewed,
        usage=asdict_usage(total),
        seconds=round(time.time() - started, 1),
    )
    (out_dir / "result.json").write_text(
        json.dumps(asdict(result), indent=2, default=str)
    )
    return result


def asdict_usage(u: llm.Usage) -> dict:
    return {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("question")
    ap.add_argument("--out", default="runs/latest")
    args = ap.parse_args()

    res = analyze(args.csv, args.question, Path(args.out))
    print("\n" + res.report)
    print(f"\n[{res.seconds}s | {res.usage}]", file=sys.stderr)


if __name__ == "__main__":
    main()