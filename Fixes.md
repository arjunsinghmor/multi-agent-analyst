# Pre-publish fix list

Work top to bottom. Each item has a verification step — do it before moving on,
because later items are hard to debug if earlier ones are still broken.

Nothing here is applied yet. This list *is* your first few commits.

---

## Phase 1 — make it run at all

### 1. Resolve CSV paths to absolute — `sandbox.py`

**Change:** at the top of `run_python()` and `describe_dataset()`, add:

```python
csv_path = str(Path(csv_path).resolve())
```

**Why:** `run_python` launches the subprocess with `cwd=workdir`, but bakes
`csv_path` into the preamble unchanged. A relative path like `data/titanic.csv`
gets re-interpreted relative to `runs/latest/work/t1/` and fails to load. Every
analyst task dies with `FileNotFoundError`.

**Verify:**
```bash
python -c "
from pathlib import Path
from sandbox import run_python
print(run_python('print(df.shape)', 'data/titanic.csv', Path('runs/tmp')).as_tool_result())
"
```
Should print the shape, not an error.

---

### 2. Fix key loading and retries — `llm.py`

**Change:** replace line 15 with:

```python
from dotenv import load_dotenv
load_dotenv()

if not os.environ.get("ANTHROPIC_API_KEY"):
    raise SystemExit("Set ANTHROPIC_API_KEY — see .env.example")

client = Anthropic(max_retries=5)
```

Add `python-dotenv>=1.0` to `requirements.txt`.

**Why:** two problems in one line. `os.environ[...]` raises `KeyError` at import
time, so a missing key surfaces as a traceback from an import rather than a
readable message. And nothing loads `.env`, which makes the `.env.example` file
a lie. The `max_retries` bump matters separately: you run up to 8 concurrent
requests, so rate-limit responses are expected, and the SDK's default of 2
retries will let runs fail randomly in ways that look like logic bugs.

**Verify:** unset the key and run `python orchestrator.py x y` — you should get
the one-line message, not a stack trace.

---

### 3. Make model IDs configurable and check them — `llm.py`

**Change:**

```python
PLANNER_MODEL = os.environ.get("PLANNER_MODEL", "claude-opus-5")
ANALYST_MODEL = os.environ.get("ANALYST_MODEL", "claude-sonnet-5")
CRITIC_MODEL  = os.environ.get("CRITIC_MODEL",  "claude-opus-5")
SYNTH_MODEL   = os.environ.get("SYNTH_MODEL",   "claude-sonnet-5")
```

Add these to `.env.example` as commented-out overrides.

**Why:** I wrote those model strings from memory and model IDs change. Confirm
the current ones at https://docs.claude.com/en/docs/about-claude/models before
committing. Reading them from env also lets a reviewer run your repo on
whatever models they have access to without editing source — and lets you
A/B a cheaper analyst model later without touching code.

**Verify:** a one-task run completes without a 404 model-not-found.

---

### 4. Don't let a malformed plan kill the run — `orchestrator.py`

**Change:** wrap the planner call (line ~46) in a retry:

```python
for attempt in range(2):
    try:
        plan = llm.call_json(...)
        break
    except json.JSONDecodeError:
        if attempt == 1:
            raise SystemExit("Planner did not return valid JSON twice; see logs/planner.json")
```

**Why:** `call_json` raises if the planner wraps its JSON in any prose. The
critic call at line 79 already handles this; the planner doesn't, so one stray
"Here's the plan:" loses the entire run — including the analyst work you already
paid for.

**Verify:** temporarily append "Explain your reasoning first." to
`PLANNER_SYSTEM` and confirm you get the clean exit message rather than a
traceback. Revert after.

---

## Phase 2 — make the numbers honest

### 5. Count planner and critic tokens — `llm.py` + `orchestrator.py`

**Change:** in `llm.py`, have `call_json` return both the parsed data and the run:

```python
def call_json(**kwargs) -> tuple[dict | list, AgentRun]:
    run = call(**kwargs)
    ...
    return json.loads(text.strip()), run
```

Update all three call sites — `orchestrator.py` planner and critic,
`evaluate.py` grader — to unpack the tuple. Collect the critic runs and add
planner + critics to `total`. Delete the NOTE comment at `orchestrator.py:113`
once it's true.

**Why:** right now the usage total covers analysts and the synthesizer only. The
critic is your most expensive component — Opus, with tool use, re-executing
everything — and it's invisible. Publishing a cost comparison that silently
omits the component you're arguing for is the one mistake in this repo that
would actually damage your credibility.

**Verify:** total input tokens for a multi-agent run should be roughly 2–4x the
baseline, not roughly equal.

---

### 6. Write eval rows incrementally — `evaluate.py`

**Change:** open a JSONL file before the loop and append each row as it
completes, instead of one `write_text` at line 105.

```python
out.mkdir(parents=True, exist_ok=True)
fh = (out / "rows.jsonl").open("a")
...
fh.write(json.dumps(row) + "\n"); fh.flush()
```

**Why:** a full eval is 20 cases x 3 trials x 2 arms = 120 pipeline runs, which
is a long time and real money. A crash at run 90 currently loses all of it. This
also lets you watch progress and kill a run that's obviously going wrong.

**Verify:** start an eval, Ctrl-C partway, confirm `rows.jsonl` has the
completed rows.

---

### 7. Guard the summary math — `evaluate.py:110`

**Change:** skip an arm if it has no rows; `ZeroDivisionError` otherwise.

**Why:** trivial, but it turns "the eval crashed at the very end after 40
minutes" into a printed table.

---

## Phase 3 — before you write the README claims

### 8. Hand-grade a sample

Grade ~20% of the eval cases yourself and compare against what `grade()` said.
Report the agreement rate in the README.

**Why:** your grader uses the same model as your critic, so you are partly
measuring whether Opus agrees with Opus. A reviewer will notice. Getting there
first — "automated grader agreed with my hand grades on 19 of 22 cases" — turns
a weakness into evidence that you understood the weakness.

### 9. Check nothing sensitive is staged

```bash
git status --ignored
git add -A && git status   # inspect before committing
```

**Why:** `runs/` holds full transcripts, which include rows of your data. It's
gitignored, but verify once. A directory committed even a single time stays in
the repo history permanently.

---

## Suggested commit sequence

```
1. Initial scaffolding: README, requirements, gitignore
2. Fix CSV path resolution in sandbox
3. Load .env, validate API key, raise SDK retry limit
4. Make model selection configurable via environment
5. Retry planner on malformed JSON
6. Count planner and critic tokens in usage totals
7. Stream eval results to JSONL
```

Commit the scaffolding first, then each fix separately. History that shows the
eval harness existing early — rather than appearing in one giant final commit —
is what makes the project read as deliberate rather than reverse-engineered.