"""Training preflight: the smartphone test set must be complete, frozen AND public.

Instructor requirement: the own test set is collected, labelled and published in a
public GitHub repository BEFORE training starts. Training therefore refuses to start
unless ALL of the following hold:

  Test set (src/testset.py, same validator as the freeze step):
    - >= 200 valid JPEG photographs, all 5 classes, all 4 conditions per object,
      unique ids/paths/hashes, paths inside data/test_public/images/, hashes unchanged,
      no overlap with training/validation images, no unlisted image files.
  Git / GitHub (configs/test_freeze.yaml: freeze_commit, github_repo):
    1. the project is a git repository,
    2. remote 'origin' points to the expected GitHub repository,
    3. freeze_commit is a full 40-character SHA that exists locally,
    4. test_manifest.csv, FREEZE.json and every test image are contained in that commit,
    5. data/test_public is unchanged since the commit (no edits, no untracked files),
    6. the commit is reachable from a branch that is CURRENTLY on the remote
       (checked live with `git ls-remote`, not with possibly stale local refs),
    7. GitHub's public API returns the commit WITHOUT authentication
       (proves that the repository and the commit are public).

If the internet is unavailable, checks 6-7 fail with an honest message: publication
cannot be confirmed, so training stays blocked. Inference and report generation do
not call this module's network checks and work offline.
No token or credential is read, stored or printed.
"""
from __future__ import annotations

import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from src.testset import TestSetError, read_manifest, test_dir, validate_frozen_test_set
from src.utils import ROOT, load_yaml

FREEZE_CONFIG = "configs/test_freeze.yaml"
SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
REPO_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


class PreflightError(RuntimeError):
    """Raised when training must not start; the message lists every problem."""


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def _remote_matches(url: str, repo: str) -> bool:
    """https://github.com/user/repo(.git) or git@github.com:user/repo(.git)."""
    url = url.strip().removesuffix(".git").lower()
    return url.endswith(f"github.com/{repo.lower()}") or url.endswith(f"github.com:{repo.lower()}")


def github_commit_is_public(repo: str, commit: str, timeout: float = 10.0) -> tuple[bool, str]:
    """Ask the public GitHub API (no authentication) whether the commit is visible.

    Returns (True, "") if visible, otherwise (False, reason). Never sends credentials.
    """
    url = f"https://api.github.com/repos/{repo}/commits/{commit}"
    request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                                   "User-Agent": "dssc5113-preflight"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        if data.get("sha") == commit:
            return True, ""
        return False, "GitHub returned a different commit"
    except urllib.error.HTTPError as e:
        return False, f"GitHub answered HTTP {e.code} (repository private or commit not pushed?)"
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return False, f"no internet connection, publication cannot be confirmed ({type(e).__name__})"


def remote_heads(root: Path) -> tuple[list[str] | None, str]:
    """Current branch-head SHAs on 'origin', read live with `git ls-remote` (network)."""
    result = _git(root, "ls-remote", "--heads", "origin")
    if result.returncode != 0:
        return None, "cannot reach the remote (offline or no access); publication not confirmed"
    return [line.split()[0] for line in result.stdout.splitlines() if line.strip()], ""


def check_git_publication(root: Path, commit: str, repo: str,
                          public_check=github_commit_is_public, heads_check=remote_heads) -> list[str]:
    """Problems with the freeze commit and its publication (empty list = OK)."""
    if not commit:
        return [f"freeze_commit is empty in {FREEZE_CONFIG}"]
    if not SHA_PATTERN.match(commit):
        return [f"freeze_commit must be the full 40-character lowercase SHA, got '{commit}'"]
    if not repo or not REPO_PATTERN.match(repo):
        return [f"github_repo must look like 'user/repository' in {FREEZE_CONFIG}"]
    top = _git(root, "rev-parse", "--show-toplevel")
    if top.returncode != 0:
        return ["the project is not a git repository"]
    if Path(top.stdout.strip()).resolve() != root.resolve():
        return ["the git repository root is not the project root"]
    remote = _git(root, "remote", "get-url", "origin")
    if remote.returncode != 0:
        return ["no git remote 'origin' is configured (the test set must be published on GitHub)"]
    if not _remote_matches(remote.stdout, repo):
        return [f"remote 'origin' does not point to github.com/{repo}"]
    if _git(root, "cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
        return [f"freeze commit {commit} does not exist in the local repository"]

    problems = []
    in_commit = set(_git(root, "ls-tree", "-r", "--name-only", commit, "--",
                         "data/test_public").stdout.split("\n"))
    required = {"data/test_public/test_manifest.csv", "data/test_public/FREEZE.json"}
    manifest = test_dir(root) / "test_manifest.csv"
    if manifest.exists():
        required |= set(read_manifest(manifest).file_path)
    missing = sorted(required - in_commit)
    if missing:
        problems.append(f"{len(missing)} test file(s) are not part of the freeze commit: {missing[:5]}")
    if _git(root, "diff", "--quiet", commit, "--", "data/test_public").returncode != 0:
        problems.append("data/test_public has changed since the freeze commit")
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "--", "data/test_public").stdout
    if untracked.strip():
        problems.append("untracked files in data/test_public (added after the freeze)")

    heads, reason = heads_check(root)
    if heads is None:
        problems.append(reason)
    elif not any(_git(root, "merge-base", "--is-ancestor", commit, h).returncode == 0 for h in heads):
        problems.append("freeze commit is not contained in any branch currently on the remote "
                        "(not pushed, or run `git fetch` if the remote has newer commits)")
    public, reason = public_check(repo, commit)
    if not public:
        problems.append(f"public GitHub check failed: {reason}")
    return problems


def check_test_freeze(root: Path = ROOT, check_git: bool = True, known_hashes=None,
                      public_check=github_commit_is_public, heads_check=remote_heads) -> dict:
    """Full preflight. Returns a summary or raises PreflightError listing every problem."""
    try:
        summary = validate_frozen_test_set(root, known_hashes=known_hashes)
        problems = []
    except TestSetError as e:
        summary, problems = {}, list(e.problems)
    if check_git and not (problems and "not frozen yet" in problems[0]):
        cfg_path = root / FREEZE_CONFIG
        cfg = load_yaml(cfg_path) if cfg_path.exists() else {}
        problems += check_git_publication(root, str(cfg.get("freeze_commit", "") or ""),
                                          str(cfg.get("github_repo", "") or ""),
                                          public_check, heads_check)
        summary["freeze_commit"] = cfg.get("freeze_commit", "")
    if problems:
        raise PreflightError("test-set preflight BLOCKED:\n  - " + "\n  - ".join(problems))
    return summary


if __name__ == "__main__":
    # python -m src.preflight  -> PASS, or BLOCKED with the list of problems (exit code 1)
    try:
        print("PREFLIGHT PASS:", check_test_freeze())
    except PreflightError as e:
        print(e)
        raise SystemExit(1)
