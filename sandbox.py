"""
Executes model-generated Python against a dataframe.

WARNING: this is a *development* sandbox. It runs code in a subprocess with a
timeout, which stops runaway loops but does NOT stop malicious code from
touching your filesystem or network. Before you show this to anyone, swap
`run_python` for a Docker container or E2B. See README.
"""

import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

TIMEOUT_SECONDS = 30
MAX_OUTPUT_CHARS = 4000

PREAMBLE = """
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)

df = pd.read_csv({csv_path!r})
"""


@dataclass
class ExecResult:
    ok: bool
    stdout: str
    stderr: str
    artifacts: list[str]  # paths to any charts the code saved

    def as_tool_result(self) -> str:
        if self.ok:
            body = self.stdout or "(code ran, but printed nothing)"
            if self.artifacts:
                body += f"\n\n[saved figures: {', '.join(self.artifacts)}]"
            return body
        return f"ERROR:\n{self.stderr}"


def run_python(code: str, csv_path: str, workdir: Path) -> ExecResult:
    """Run `code` with `df` preloaded from csv_path. Returns captured output."""
    workdir.mkdir(parents=True, exist_ok=True)
    before = set(workdir.glob("*.png"))

    script = PREAMBLE.format(csv_path=csv_path) + "\n" + textwrap.dedent(code)

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        script_path = f.name

    try:
        proc = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            cwd=workdir,
        )
    except subprocess.TimeoutExpired:
        return ExecResult(False, "", f"Timed out after {TIMEOUT_SECONDS}s", [])
    finally:
        Path(script_path).unlink(missing_ok=True)

    new_figs = sorted(p.name for p in set(workdir.glob("*.png")) - before)

    return ExecResult(
        ok=proc.returncode == 0,
        stdout=proc.stdout[:MAX_OUTPUT_CHARS],
        stderr=proc.stderr[-MAX_OUTPUT_CHARS:],
        artifacts=new_figs,
    )


def describe_dataset(csv_path: str, n_sample: int = 5) -> str:
    """Cheap schema summary. Send this to agents instead of the whole file."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    lines = [
        f"shape: {df.shape[0]} rows x {df.shape[1]} columns",
        "",
        "columns:",
    ]
    for col in df.columns:
        nulls = df[col].isna().sum()
        uniq = df[col].nunique()
        lines.append(
            f"  {col} ({df[col].dtype}) — {uniq} unique, {nulls} null"
        )
    lines += ["", f"first {n_sample} rows:", df.head(n_sample).to_string()]
    return "\n".join(lines)