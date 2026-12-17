"""Git synchronization helpers for pushing snapshot and app updates to GitHub."""

from __future__ import annotations

import shutil
import subprocess
from datetime import date
from pathlib import Path


def find_git_executable() -> str | None:
    """Locate git executable on PATH or default Windows Git install path."""
    found = shutil.which("git")
    if found:
        return found
    win_default = Path(r"C:\Program Files\Git\cmd\git.exe")
    return str(win_default) if win_default.exists() else None


def commit_and_push_to_github(
    pathspecs: list[str],
    commit_message: str,
    unchanged_message: str,
    pushed_message: str,
    repo_dir: Path | None = None,
) -> tuple[bool, str]:
    """Stage matching pathspecs, commit if changed, rebase onto origin/main, and push."""
    git_exe = find_git_executable()
    if not git_exe:
        return False, "Git CLI was not found on this machine."

    target_dir = str(repo_dir or Path(__file__).resolve().parent)

    def _run_git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [git_exe, *args],
            cwd=target_dir,
            capture_output=True,
            text=True,
            timeout=60,
        )

    add_res = _run_git("add", "-A", "--", *pathspecs)
    if add_res.returncode != 0:
        return False, add_res.stderr.strip() or "git add failed."

    diff_res = _run_git("diff", "--cached", "--quiet", "--", *pathspecs)
    has_staged = diff_res.returncode == 1
    if diff_res.returncode not in (0, 1):
        return False, diff_res.stderr.strip() or "git diff check failed."

    committed = False
    if has_staged:
        commit_res = _run_git("commit", "--only", "-m", commit_message, "--", *pathspecs)
        if commit_res.returncode != 0:
            return False, commit_res.stderr.strip() or commit_res.stdout.strip() or "git commit failed."
        committed = True

    fetch_res = _run_git("fetch", "origin", "main")
    if fetch_res.returncode == 0:
        ahead_res = _run_git("rev-list", "--count", "origin/main..HEAD")
        ahead_count = (
            int(ahead_res.stdout.strip())
            if ahead_res.returncode == 0 and ahead_res.stdout.strip().isdigit()
            else 0
        )
        if not committed and ahead_count == 0:
            return True, unchanged_message
        behind_res = _run_git("rev-list", "--count", "HEAD..origin/main")
        behind_count = (
            int(behind_res.stdout.strip())
            if behind_res.returncode == 0 and behind_res.stdout.strip().isdigit()
            else 0
        )
        if behind_count > 0:
            rebase_res = _run_git("pull", "--rebase", "--autostash", "origin", "main")
            if rebase_res.returncode != 0:
                _run_git("rebase", "--abort")
                return False, rebase_res.stderr.strip() or rebase_res.stdout.strip() or "git pull --rebase failed."
    elif not committed:
        return True, unchanged_message

    push_res = _run_git("push", "origin", "main")
    if push_res.returncode != 0:
        return False, push_res.stderr.strip() or push_res.stdout.strip() or "git push failed."

    return True, pushed_message


def push_db_to_github(
    repo_dir: Path | None = None,
    *,
    commit_message: str | None = None,
    unchanged_message: str = "Database unchanged — GitHub & Streamlit Cloud are already up to date.",
    pushed_message: str = "Pushed updated snapshot to GitHub; Streamlit Cloud will redeploy shortly.",
) -> tuple[bool, str]:
    """Stage, commit, and push data/nse_dashboard.db to origin main."""
    return commit_and_push_to_github(
        pathspecs=["data/nse_dashboard.db"],
        commit_message=commit_message or f"Refresh market snapshot ({date.today().isoformat()})",
        unchanged_message=unchanged_message,
        pushed_message=pushed_message,
        repo_dir=repo_dir,
    )


def push_app_changes_to_github(repo_dir: Path | None = None) -> tuple[bool, str]:
    """Stage, commit, and push local app/code/config changes (excluding DB snapshot) to origin main."""
    return commit_and_push_to_github(
        pathspecs=[".", ":!data/nse_dashboard.db"],
        commit_message=f"Update dashboard app ({date.today().isoformat()})",
        unchanged_message="No local app changes to push — GitHub & Streamlit Cloud are already up to date.",
        pushed_message="Pushed app changes to GitHub; Streamlit Cloud will redeploy shortly.",
        repo_dir=repo_dir,
    )
