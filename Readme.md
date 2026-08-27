# Multi-agent data analyst

An orchestrator splits a data question into independent tasks, analysts answer
them in parallel by writing and running Python, and a critic re-executes each
analyst's code to check that the numbers they reported are the numbers their
code actually produced.

The critic is the point. LLMs writing data analysis will state a mean that
isn't the mean — the code is right, the prose drifts. Re-running the code and
diffing the claim against the output catches that.

## Setup

```bash
pip install anthropic pandas numpy matplotlib
export ANTHROPIC_API_KEY=sk-...
python orchestrator.py data/titanic.csv "Did class affect survival?"
```

## Architecture

```
question + schema
        |
    planner            opus, no data access, schema only
        |
   3-6 independent tasks
        |
   [analyst] x N       sonnet + run_python, parallel, isolated workdirs
        |
   [critic]  x N       opus + run_python, re-executes independently
        |
   synthesizer         verdicts are binding: refuted findings are dropped
        |
     report
```

Each agent gets its own context. The analyst sees one question, not all six.
The critic sees the analyst's output but re-derives the numbers rather than
trusting them.

## Files

| | |
|---|---|
| `llm.py` | API wrapper + the tool-use loop. The whole "framework", ~130 lines. |
| `agents.py` | The four system prompts. Most of the real work is here. |
| `sandbox.py` | Code execution + schema summarisation. |
| `orchestrator.py` | Fan-out, fan-in, verdict handling. |
| `evaluate.py` | Multi-agent vs single-agent, scored against known answers. |

## Build order

1. Get `baseline()` in `evaluate.py` working alone. One agent, one loop.
2. Write 20–30 cases in `cases.json`. Compute every reference answer yourself
   in a notebook first. This is the tedious part and the part that makes the
   project credible.
3. Run the eval on the baseline. Now you have a number.
4. Add planner + analysts. Re-run. Did it help?
5. Add the critic. Re-run. This is where you expect the gain.

Building the baseline first is what lets you prove the rest was worth it.

## Before you publish

- **Replace the sandbox.** `sandbox.py` shells out to `subprocess` with a
  timeout. That stops infinite loops, not `rm -rf`. Use Docker or E2B. Anyone
  reviewing this will check, and it's a fast way to lose credibility.
- **Fix the token accounting.** `call_json` discards its `AgentRun`, so planner
  and critic usage isn't counted. Cost numbers are wrong until you fix it.
- **Run each case 3+ times.** These pipelines are noisy. A single run per case
  is a coin flip you'll mistake for a result.

## Writing it up

Put the eval table at the top of the README. Report what didn't work as
carefully as what did — the multi-agent version will lose on latency and cost,
and probably on some cases outright.

A README saying *"the critic caught 8 of 11 hallucinated statistics but tripled
token cost and quadrupled latency — worth it for analysis you'll act on, not
for exploration"* is worth far more than one claiming everything worked. It
shows you measured. Most projects in this space didn't.

Known failure modes worth documenting when you hit them: the planner writing
tasks that secretly depend on each other, the critic rubber-stamping when the
analyst sounds confident, and the synthesizer quietly reinstating a refuted
finding because it fits the narrative.