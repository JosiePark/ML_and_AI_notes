"""PreToolUse hook: keep README.md in step with structural changes.

Runs before every Bash tool call. If the command is a `git commit` and the
staged changes alter the repo's structure or workflow, but README.md is not
staged, the commit is blocked (exit code 2) and Claude is told to review the
README first.

If the README has been reviewed and is already accurate, Claude can commit
anyway by ending the command with the bash comment `# readme-ok`.
"""

import json
import re
import subprocess
import sys
from fnmatch import fnmatch

# Modified files that change how the repo is laid out, built or worked on.
STRUCTURAL_PATTERNS = [
    "docs/index.md",
    "docs/notes/index.md",
    "docs/notes/*/index.md",
    "docs/conf.py",
    "pyproject.toml",
    ".pre-commit-config.yaml",
    ".github/workflows/*",
    "CLAUDE.md",
    "*/CLAUDE.md",
    ".claude/*",
]

GIT_COMMIT = re.compile(r"(^|[;&|(\s])git\s+(-\S+\s+)*commit\b")


def staged_changes() -> list[tuple[str, str]]:
    """Return (status, path) pairs for the staged changes."""
    out = subprocess.run(
        ["git", "diff", "--cached", "--name-status", "-M"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    changes = []
    for line in out.splitlines():
        parts = line.split("\t")
        status, path = parts[0][0], parts[-1]
        changes.append((status, path))
    return changes


def main() -> int:
    payload = json.load(sys.stdin)
    command = payload.get("tool_input", {}).get("command", "")
    if not GIT_COMMIT.search(command) or "# readme-ok" in command:
        return 0

    try:
        changes = staged_changes()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 0  # not a git repo or git missing: don't get in the way

    paths = {path for _, path in changes}
    if "README.md" in paths:
        return 0

    reasons = []
    for status, path in changes:
        if status in "ADRC":
            verb = {"A": "added", "D": "deleted", "R": "renamed", "C": "copied"}[status]
            reasons.append(f"{verb}: {path}")
        elif any(fnmatch(path, pattern) for pattern in STRUCTURAL_PATTERNS):
            reasons.append(f"modified: {path}")

    if not reasons:
        return 0

    print(
        "Commit blocked: these staged changes may affect README.md, "
        "which is not staged:\n  "
        + "\n  ".join(reasons)
        + "\n\nReview README.md against these changes (layout tree, 'Adding a note' "
        "steps, build and test commands, purpose). If it needs updating, edit it, "
        "`git add README.md` and retry the commit. If it is already accurate, retry "
        "the same commit command with ` # readme-ok` appended, and tell the user "
        "you checked it.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
