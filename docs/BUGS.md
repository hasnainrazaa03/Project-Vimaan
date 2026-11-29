# Known Bugs — Historical Changelog

> This file is the **historical record** of the Phase 0 audit. It is not
> where work is tracked now. Work is planned and recorded in
> [PHASE_PLAN.md](PHASE_PLAN.md) and done in pull requests; bugs found along
> the way are written up in the phase that found them. GitHub Issues are open
> for reports (for example from trying Vimaan on Windows or Linux), but the
> project has no labels or triage there.
>
> Current limits and known issues: the README's
> [Autopilot warnings](../README.md#autopilot-warnings),
> [Wake word](../README.md#wake-word) and
> [Platform notes](../README.md#platform-notes), and the
> [roadmap](ROADMAP.md).

Severity legend: 🔴 critical · 🟠 high · 🟡 medium · ⚪ minor.

---

## Phase 0 audit — final status

The commit IDs below are from after the 2026-06-30 history rewrite
([HARDENING.md](HARDENING.md)); the IDs from before it no longer exist.

| ID | Severity | Area | Status | Commit / Notes |
| --- | --- | --- | --- | --- |
| B-001 | 🔴 | Legacy plugin | **done** | `1df687d` — deprecation banner; active plugin is `plugin/PI_VimaanCoPilot.py` |
| B-002 | 🔴 | Security | **done** | 2026-08-22 — token revoked at huggingface.co and `scratch/token_HF.txt` deleted; never committed |
| B-003 | 🟠 | ML core | **done** | `1df687d` — auto-pip block removed; clean ImportError |
| B-004 | 🟠 | Training | **done** | `1df687d` — unused num2words import removed |
| B-005 | 🟠 | Plugin handlers | **done** | `1df687d` — state-aware toggles; explicit on/off |
| B-006 | 🟠 | Plugin audio | **done** | `1df687d` — STT on worker thread + queue; bounded timeout |
| B-007 | 🟠 | Packaging | **done** | `e567fb2` — `core/` → `vimaan_nlu/`; all call sites updated |
| B-008 | 🟡 | Tests | **done** | `1df687d` — out-of-scope chit-chat tests pruned |
| B-009 | 🟡 | ML core | **done** | `bcbed68` — `__init__.py` now lazy via PEP 562 `__getattr__` |
| B-010 | 🟡 | Hygiene | **done** | `e567fb2` — `normalization_backup.py` removed |
| B-011 | 🟡 | Hygiene | **done** | `e567fb2` — all `__pycache__/` untracked |
| B-012 | 🟡 | Repo size | **done** | `e567fb2` — `models/` and `datasets/` gitignored |
| B-013 | ⚪ | Hygiene | **done** | `e567fb2` — `MISC/` folder dissolved into `docs/` |
| B-014 | ⚪ | Plugin | **done** | `1df687d` — log path uses `Path.home() / Vimaan_Logs` |
| B-015 | ⚪ | Tooling | **done** | `bcbed68` — pytest + ruff + pre-commit + GitHub Actions CI |

**Outstanding from Phase 0: none.** B-002 (revoke the compromised
HuggingFace token) was closed on 2026-08-22 — every Phase 0 finding is
now shipped.

---

## Detailed write-ups

The original per-bug write-ups (symptom, impact, fix) are preserved in
git history. To read them at any time:

```bash
git show 1df687d:docs/BUGS.md | less
```

Or browse on GitHub:
https://github.com/hasnainrazaa03/Project-Vimaan/blob/1df687d/docs/BUGS.md
