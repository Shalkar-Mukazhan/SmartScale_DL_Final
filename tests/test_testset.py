"""SOFTWARE TESTS ONLY - smartphone test-set validation, freeze and GitHub preflight
on temporary synthetic folders and temporary git repositories (never the project)."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

from src.preflight import PreflightError, check_git_publication, check_test_freeze
from src.testset import (TestSetError, freeze_test_set, read_manifest, validate_frozen_test_set,
                         validate_manifest)
from src.utils import sha256_file
from tests.fixtures import git, make_git_repo, make_test_set

PUBLIC_OK = lambda repo, commit: (True, "")                         # noqa: E731 (network mocked)


class TestValidator(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.m = make_test_set(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def problems(self, m=None, **kw):
        return " | ".join(validate_manifest(self.m if m is None else m, self.root, known_hashes=set(), **kw))

    def test_valid_set_passes(self):
        self.assertEqual(validate_manifest(self.m, self.root, known_hashes=set()), [])
        self.assertEqual(len(self.m), 200)

    def test_too_few_and_missing_class(self):
        m = self.m[self.m.true_label != "cucumber"]
        text = self.problems(m)
        self.assertIn("at least 200", text)
        self.assertIn("classes without any photograph: ['cucumber']", text)
        self.assertIn("not listed in the manifest", text)          # cucumber files still on disk

    def test_more_than_200_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            m = make_test_set(Path(d), objects_per_class=12)        # 240 photographs
            self.assertEqual(validate_manifest(m, Path(d), known_hashes=set()), [])

    def test_duplicates(self):
        m = self.m.copy()
        m.loc[1, "image_id"] = m.loc[0, "image_id"]
        self.assertIn("duplicate image_id", self.problems(m))
        m = self.m.copy()
        m.loc[1, "file_path"] = m.loc[0, "file_path"]
        self.assertIn("duplicate file_path", self.problems(m))
        # identical bytes = duplicate photograph
        src, dst = self.root / self.m.file_path[0], self.root / self.m.file_path[1]
        dst.write_bytes(src.read_bytes())
        m = self.m.copy()
        m.loc[1, "sha256"] = sha256_file(dst)
        self.assertIn("duplicate sha256", self.problems(m))

    def test_object_ids(self):
        m = self.m.copy()
        m.loc[m.object_id == "apple_01", "object_id"] = "apple-1"
        self.assertIn("must look like apple_01", self.problems(m))
        m = self.m.copy()
        m.loc[m.image_id == "banana_01_normal_none", "object_id"] = "apple_01"   # reused across classes
        text = self.problems(m)
        self.assertIn("used for different products", text)

    def test_missing_condition_and_missing_file(self):
        # revised design (2026-12-20): an object need not appear in all four conditions
        m = self.m[self.m.image_id != "tomato_03_low_transparent"]
        self.assertNotIn("lacks condition", self.problems(m))
        os.remove(self.root / self.m.file_path[5])
        self.assertIn("file is missing", self.problems())

    def test_invalid_jpeg(self):
        (self.root / self.m.file_path[0]).write_bytes(b"not a jpeg")
        self.assertIn("cannot decode image", self.problems(check_hashes=False))
        from PIL import Image
        Image.new("RGB", (10, 10)).save(self.root / self.m.file_path[1], format="PNG")  # PNG named .jpg
        self.assertIn("not a JPEG file", self.problems(check_hashes=False))

    def test_paths(self):
        for bad, expected in [("/tmp/x.jpg", "absolute path"),
                              ("data/test_public/images/apple/../../secret.jpg", "path traversal"),
                              ("data/other/apple/x.jpg", "must be data/test_public/images"),
                              ("data/test_public/images/banana/apple_01_normal_none.jpg", "class folder")]:
            m = self.m.copy()
            m.loc[0, "file_path"] = bad
            self.assertIn(expected, self.problems(m), bad)

    def test_symlink_escape(self):
        outside = self.root / "outside.jpg"
        (self.root / self.m.file_path[0]).rename(outside)
        os.symlink(outside, self.root / self.m.file_path[0])
        self.assertIn("resolves outside", self.problems())

    def test_unlisted_image_and_train_overlap(self):
        from PIL import Image
        Image.new("RGB", (8, 8)).save(self.root / "data/test_public/images/apple/extra.jpg")
        self.assertIn("not listed in the manifest", self.problems())
        overlap = validate_manifest(self.m, self.root, known_hashes={self.m.sha256[3]})
        self.assertTrue(any("identical to training/validation" in p for p in overlap))

    def test_invalid_metadata_values(self):
        m = self.m.copy()
        m.loc[0, "lighting"] = "dark"
        m.loc[1, "background"] = ""
        text = self.problems(m)
        self.assertIn("invalid lighting", text)
        self.assertIn("empty background", text)


class TestFreeze(unittest.TestCase):
    def test_freeze_then_modification_detected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            make_test_set(root)
            freeze = freeze_test_set(root, known_hashes=set())
            self.assertEqual(freeze["n_images"], 200)
            self.assertEqual(validate_frozen_test_set(root, known_hashes=set())["n_images"], 200)
            with self.assertRaises(TestSetError):
                freeze_test_set(root, known_hashes=set())          # a freeze is final
            first = read_manifest(root / "data/test_public/test_manifest.csv").file_path[0]
            (root / first).write_bytes((root / first).read_bytes() + b"\x00")
            with self.assertRaises(TestSetError) as ctx:
                validate_frozen_test_set(root, known_hashes=set())
            self.assertIn("SHA-256 differs", str(ctx.exception))

    def test_invalid_set_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m = make_test_set(root)
            m.iloc[:20].to_csv(root / "data/test_public/test_manifest.csv", index=False)
            before = (root / "data/test_public/test_manifest.csv").read_bytes()
            with self.assertRaises(TestSetError):
                freeze_test_set(root, known_hashes=set())
            self.assertFalse((root / "data/test_public/FREEZE.json").exists())
            self.assertEqual((root / "data/test_public/test_manifest.csv").read_bytes(), before)


class TestGitPublication(unittest.TestCase):
    """Temporary repositories; network calls (ls-remote, GitHub API) are replaced by fakes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_test_set(self.root, freeze=True)
        self.repo = "someone/produce-test"

    def tearDown(self):
        self.tmp.cleanup()

    def heads(self, sha):
        return lambda root: ([sha], "")

    def test_missing_remote(self):
        sha = make_git_repo(self.root, remote=None)
        p = check_git_publication(self.root, sha, self.repo, PUBLIC_OK, self.heads(sha))
        self.assertIn("no git remote 'origin'", " ".join(p))

    def test_wrong_remote_and_short_sha(self):
        sha = make_git_repo(self.root, remote="https://github.com/other/repo.git")
        self.assertIn("does not point to", " ".join(check_git_publication(
            self.root, sha, self.repo, PUBLIC_OK, self.heads(sha))))
        self.assertIn("full 40-character", " ".join(check_git_publication(
            self.root, sha[:7], self.repo, PUBLIC_OK, self.heads(sha))))

    def test_published_commit_passes(self):
        sha = make_git_repo(self.root)
        self.assertEqual(check_git_publication(self.root, sha, self.repo, PUBLIC_OK, self.heads(sha)), [])
        (self.root / "configs").mkdir()
        (self.root / "configs/test_freeze.yaml").write_text(
            yaml.safe_dump({"freeze_commit": sha, "github_repo": self.repo}))
        summary = check_test_freeze(self.root, known_hashes=set(), public_check=PUBLIC_OK,
                                    heads_check=self.heads(sha))
        self.assertEqual(summary["n_images"], 200)

    def test_unpublished_or_offline(self):
        sha = make_git_repo(self.root)
        other = "0" * 40
        p = " ".join(check_git_publication(self.root, sha, self.repo, PUBLIC_OK, self.heads(other)))
        self.assertIn("not contained in any branch currently on the remote", p)
        offline = lambda root: (None, "cannot reach the remote (offline or no access)")   # noqa: E731
        not_public = lambda repo, c: (False, "GitHub answered HTTP 404")                  # noqa: E731
        p = " ".join(check_git_publication(self.root, sha, self.repo, not_public, offline))
        self.assertIn("cannot reach the remote", p)
        self.assertIn("HTTP 404", p)

    def test_changes_after_freeze(self):
        sha = make_git_repo(self.root)
        f = next((self.root / "data/test_public/images/apple").iterdir())
        f.write_bytes(f.read_bytes() + b"\x00")
        (self.root / "data/test_public/images/apple/new_photo.jpg").write_bytes(b"x")
        p = " ".join(check_git_publication(self.root, sha, self.repo, PUBLIC_OK, self.heads(sha)))
        self.assertIn("changed since the freeze commit", p)
        self.assertIn("untracked files", p)

    def test_test_files_not_in_commit(self):
        git(self.root, "init", "-q")
        git(self.root, "remote", "add", "origin", "https://github.com/someone/produce-test.git")
        git(self.root, "add", "data/test_public/test_manifest.csv")
        git(self.root, "commit", "-q", "-m", "only the manifest")
        sha = git(self.root, "rev-parse", "HEAD")
        p = " ".join(check_git_publication(self.root, sha, self.repo, PUBLIC_OK, self.heads(sha)))
        self.assertIn("not part of the freeze commit", p)

    def test_preflight_blocks_without_config(self):
        make_git_repo(self.root)
        with self.assertRaises(PreflightError) as ctx:
            check_test_freeze(self.root, known_hashes=set(), public_check=PUBLIC_OK,
                              heads_check=lambda r: ([], ""))
        self.assertIn("freeze_commit is empty", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
