"""PostToolUse hook: keep docstrings in step with the code after each commit.

Runs after every Bash tool call. If the command was a `git commit` and the new
commit changed Python files in `src/`, Claude is told to check the docstrings
in those files against the code, fix any that are out of date, and commit the
fixes as a separate follow-up commit.

The follow-up commit ends its command with the bash comment `# docstrings-ok`,
which this hook skips, so it does not trigger itself. The same marker can be
used on any commit that should skip the check.
"""

import json
import re
import subprocess
import sys
import time

GIT_COMMIT = re.compile(r"(^|[;&|(\s])git\s+(-\S+\s+)*commit\b")
MARKER = "# docstrings-ok"
RECENT_SECONDS = 120  # HEAD older than this was not made by the command that just ran


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    payload = json.load(sys.stdin)
    command = payload.get("tool_input", {}).get("command", "")
    if not GIT_COMMIT.search(command) or MARKER in command:
        return 0

    try:
        sha = git("rev-parse", "--short", "HEAD")
        committed_at = int(git("log", "-1", "--format=%ct", "HEAD"))
        # Files added or modified by the commit; deleted files have no docstrings left
        changed = git(
            "diff-tree",
            "--no-commit-id",
            "--name-only",
            "-r",
            "--root",
            "--diff-filter=d",
            "HEAD",
        )
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return 0  # not a git repo, no commits yet, or git missing

    # If the commit command failed (e.g. nothing to commit), HEAD is an older commit
    if time.time() - committed_at > RECENT_SECONDS:
        return 0

    files = [
        path for path in changed.splitlines() if path.startswith("src/") and path.endswith(".py")
    ]
    if not files:
        return 0

    reason = (
        f"Commit {sha} changed Python files in src/:\n  "
        + "\n  ".join(files)
        + "\n\nCheck that the docstrings in these files still describe what the code "
        "does:\n\n"
        f"1. Run the `docstring-writer` agent on commit {sha} and these files. It "
        "checks each changed class, method and function against its docstring, "
        "fixes docstrings that are out of date, and changes no code.\n"
        "2. If it changed anything: follow the Git rules in CLAUDE.md before staging, "
        "stage only the files it edited, and commit them as a separate commit (e.g. "
        f'"Update docstrings to match {sha}"). End that commit command with '
        f"` {MARKER}` so this check does not run on it again.\n"
        "3. If every docstring was already accurate, make no commit.\n\n"
        "Tell the user in one line what changed, or that the docstrings were already "
        "accurate, and pass on any likely bugs or untested behaviour the agent reports."
    )
    print(json.dumps({"decision": "block", "reason": reason}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
