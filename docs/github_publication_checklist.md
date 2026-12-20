# GitHub Publication Checklist

Run through this list before the first `git push` and before every later push.
Nothing here is automatic: the author decides and pushes.

## Privacy and licences

- [ ] `python scripts/privacy_audit.py scan` → **0 findings** (e-mail addresses, absolute
      paths, local user name, secrets/tokens, EXIF in JPEGs; matched values are not printed).
- [ ] Author e-mail addresses from Flickr metadata are replaced by
      `redacted_email_author_<hash>` (`python scripts/privacy_audit.py redact`; originals are
      backed up in `data/private/metadata_originals/`, which is git-ignored). Attribution is
      kept through `author_profile_url` and `landing_url` (CC BY requirement).
- [ ] `data/private/`, `data/raw/` originals, `weights/`, `.venv/`, `data/splits/archive/`,
      `results/figures/human_audit/` are listed in `.gitignore`
      (`git status --ignored` to confirm).
- [ ] Training/validation images are only redistributed if their licence allows it
      (Open Images: CC BY 2.0 → keep the attribution columns). Otherwise publish only the
      manifests and the download script.
- [ ] Smartphone test images: viewed on `data/private/phone_work/privacy_check/*.png`
      (no faces, documents, screens, addresses); EXIF/GPS removed by the export.
- [ ] No tokens, passwords or API keys in configs, notebooks, logs (`results/runs/*/error.txt`
      paths are already shortened to `<project>` and `~`).
- [ ] Notebook outputs contain no local paths (`grep -n "/Users/" notebooks/*.ipynb`).

## Test-set freeze

- [ ] `python scripts/validate_phone_test.py` → PASSED.
- [ ] `python scripts/freeze_test_set.py` → `FREEZE.json` written.
- [ ] `git add data/test_public && git commit -m "Freeze smartphone test set" && git push`.
- [ ] Repository visibility is **public** (GitHub → Settings → General → Danger zone).
- [ ] `git rev-parse HEAD` → full 40-character hash into `configs/test_freeze.yaml`
      (`freeze_commit`), `github_repo: owner/repo`; commit and push this config change.
- [ ] Open `https://github.com/<owner>/<repo>/commit/<hash>` in a private browser window
      (not logged in): the commit and `data/test_public/` are visible.
- [ ] `python -m src.preflight` → PASS (checks remote, live branch, public API, hashes).

## Before the final submission

- [ ] `python -m unittest discover -s tests -t . -v` → OK.
- [ ] `python scripts/create_splits.py --validate-only` → PASSED.
- [ ] README commands work from a fresh clone (except data that is not redistributed).
- [ ] Every reported number comes from `results/` files produced by the code; prices are
      marked SIMULATED/placeholder until real receipt prices are entered.

## Publication workflow (prepared 2026-12-20, repository `smartscale-ai`)

1. Import and export (after the author's review):
   `python scripts/review_phone_photos.py import ~/Downloads/human_confirmation_v2.csv`
   `python scripts/review_phone_photos.py export`
   `python scripts/validate_phone_test.py`
   Check the privacy sheets, then run `python scripts/freeze_test_set.py`.
2. Commit 1 (freeze): `git init -b main`, then
   `git add .gitignore README.md docs/analysis_plan.md data/test_public data/stress_test`,
   then `git commit -m "Freeze smartphone test set"`.
3. Publish: `gh repo create smartscale-ai --public --source . --remote origin --push`.
4. Commit 2: write `git rev-parse HEAD` of commit 1 and `<user>/smartscale-ai` into
   `configs/test_freeze.yaml`, then `git add -A` (the .gitignore excludes private data), commit and push.
5. `python -m src.preflight` must print PASS before any training.
