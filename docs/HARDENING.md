# Hardening Log

A running record of security/robustness hardening passes. Newest first.

Since the end of October 2026, fixes and the checks that found them are
recorded phase by phase in [PHASE_PLAN.md](PHASE_PLAN.md) and in
[CHANGELOG.md](../CHANGELOG.md), not here.

---

## Later audits

Both write-ups are in `planning/`, which is gitignored: they are local working
notes and are not in a fresh clone.

- **2026-10 — in-sim work** (`planning/PROJECT_MASTER_DOC.md`, §12.1): bugs
  only a real flight or a stricter check could find, all fixed. Among them:
  the audio-capture thread starved of Python's GIL inside X-Plane (now a
  separate worker process), Google speech recognition with no timeout, spoken
  number groups added up ("one eighty" heard as 81), fragments acted on at
  high confidence (now a command-word guard), and a failed read-back that said
  nothing.
- **2026-08 — full codebase audit** (`planning/AUDIT_2026-08.md`): the
  evaluation leaked the training set (84.9% of the "test" rows were in the
  training partition), the data pipeline corrupted slot labels, and the
  normaliser mangled common spoken numbers. Fixed in tiers (trustworthy
  evaluation, data pipeline, runtime correctness, dashboard, hygiene), then
  retrained as v11.

---

## 2026-06-29 — Hardening sweep (branch `chore/hardening-sweep`)

Full-codebase audit + remediation. 145 tests pass (11 new), ruff + format clean.

### Shipped (4 commits)

| Area | Change | Commit |
| --- | --- | --- |
| **Dependencies** | Pinned `requirements.txt` with lower bounds + next-major caps (so a breaking major like transformers 4→5 can't land silently). `torch>=2.6` chosen as the floor because that's where `torch.load` defaults to `weights_only=True`. Split legacy-only heavy deps (`openai-whisper`, `joblib`, `sentence-transformers`) into `requirements-legacy.txt`. | `chore(deps)` |
| **Dependencies** | Removed the runtime `pip install num2words` fallback from `ML/data/clean_*` + `verify_dataset.py` (supply-chain / repro footgun); now a clean `ImportError`. | `chore(deps)` |
| **Security** | `dashboard /api/predict` accepted an arbitrary `model_path` → `from_pretrained` + `torch.load` (traversal / arbitrary-load, reachable on localhost via DNS-rebinding). Added `safe_model_path()` to confine it under `MODELS_ROOT`, mirroring how `/api/train/start` validates its dataset. | `fix(security)` |
| **Security** | `model_loader.py` now passes `torch.load(..., weights_only=True)` explicitly (defence-in-depth for the whole `torch>=2.6` floor). | `fix(security)` |
| **Correctness/UX** | Plugin now handles non-actionable intents (`None`, `ask_status_generic`, `ask_time`, `chit_chat_greeting`) gracefully instead of "Command not found". `None` = silent reject; others get a short ack. No retrain needed. | `refactor(nlu)` |
| **Hygiene** | Trimmed dead `IMPLICIT_STATE_INTENTS` (`toggle_autopilot_3`/`engine_3`/`engine_4`) + added a schema-consistency test. | `refactor(nlu)` |
| **Repo** | Untracked the v1–v9 weights + generated datasets (they were tracked despite `.gitignore`/docs claiming otherwise — the ignore rules were added *after* the files were committed). Working-tree copies preserved. Initially done via `git rm --cached`; **subsumed by the history rewrite below**, which removes them from all history. | `chore(repo)` (pruned by rewrite) |
| **Repo / LFS** | **History rewrite** (`git filter-repo`) purged `ML/models/**` + generated datasets from all commits; **Git LFS retired** in favour of GitHub Releases for weight distribution (`scripts/publish_model.sh` / `fetch_model.sh`, `docs/MODEL_DISTRIBUTION.md`). `git lfs prune` reclaimed the local LFS cache. `main` + the PR branch were force-pushed. | rewrite + `chore(lfs)` |

Notes:
- The weights **were** in Git LFS until it was retired on 2026-06-30 (`.gitattributes` now holds only a note saying so); the 2.2 GB lived in `.git/lfs`, not pack history (which was ~12 MB). So the rewrite reclaimed local space and cleaned history, but GitHub's **remote** LFS store is not auto-GC'd — see `docs/MODEL_DISTRIBUTION.md`.
- The pre-commit `check-added-large-files` (2 MB) + `detect-private-key` guards already existed — the weights pre-date them. No pre-commit change was needed.

### Outstanding — owner actions

1. **✅ RESOLVED (2026-08-22) — HuggingFace token revoked.** The `hf_…` token formerly at `scratch/token_HF.txt` has been revoked at <https://huggingface.co/settings/tokens> and the file deleted from disk. It was never committed (verified) and `scratch/` is gitignored, so there is no history exposure. Closes master-plan **B-002**, the last open item from the Phase 0 audit.
2. **🟠 Reclaim GitHub's remote LFS storage.** The history rewrite removed the LFS pointers, but GitHub keeps the ~2.2 GB of LFS objects until the repo is deleted/recreated or GitHub Support purges them. Only needed if the LFS quota matters.
3. **✅ Moot — collaborator re-clone.** The force-push rewrote every SHA, but the only other commit author contributed a single legacy-prototype commit; there are no active collaborators with stale clones.

### Proposed follow-ups, and where they stand (2026-11-29)

- **End-to-end inference tests: exist, but not in CI.** `tests/test_gold_nlu.py`, `tests/test_real_voice.py` and `tests/test_gold_audio.py` run the real model; they are marked `requires_torch` and skipped in CI, which installs no torch. `scripts/model_gate.py` and `scripts/question_gate.py` run the full gate on a candidate model, locally. CI itself still never loads a model.
- **`ask_time`: done.** It answers the sim's Zulu or local time (`sim/time/zulu_time_sec`, `sim/time/local_time_sec`).
- **Bare `except` (E722): still open.** E722 is still ignored for the whole repo in `pyproject.toml`; two bare `except:` remain, both in `ML/vimaan_nlu/normalization.py`.
- **Dead `ML/utils/debug.py`: done.** Deleted in the 2026-08 audit's hygiene pass.
