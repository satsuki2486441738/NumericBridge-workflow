# Stage playbook for local delivery

## Local delivery

Methods: [checkpoint validator](../../precision-compare/scripts/case_state.py), [contribution decisions](../../precision-repair/SKILL.md#declare-contribution-decisions).

- Reconcile all jobs and evidence against `request.json`. Keep `in_progress` while required work can still run or jobs remain active.
- If diagnosis was entered, record a conclusion (`diagnosis_state.py conclude --state diagnosis.json --classification CLASS --summary TEXT`), pass `diagnosis_state.py audit --state diagnosis.json --case-dir .`, and export `diagnosis_state.py decisions --state diagnosis.json --case-dir . --output result/contribution-decisions.json` (linked in `delivery_summary.delivery.contribution_decisions` when `contribution_decisions=required_on_diagnosis`). If no diagnosis was entered, report `N/A` and do not create an empty diagnosis.
- Delivery outcomes:
  - `pass` or `gap` after numerical failure: `acceptance_restored` (changed) or `acceptance_retested` (unchanged when `restore_original_acceptance`).
  - Other `pass` or `gap`: `acceptance_passed`.
  - `fail` with explicit standalone `measure_only` (no `completion_goal`): `bounded_attribution` without claiming a cause.
  - `fail` with standalone diagnostic scope complete (no `completion_goal`): `bounded_attribution` with audited `diagnosis.json` linked in `delivery_summary.delivery.diagnosis_evidence` and `delivery.evidence`.
  - Reproduced native failure without numerical acceptance: record `original.native_failure` and `verdict: not_run`.
  - Required work blocked and jobs settled: deliver `partial` with `open_items`, `resume_when`, tested evidence, exact blocker, and smallest grant needed to resume (do not submit).
- Write the local report (versions, coverage, criterion, verdict, blockers, focused results, paired metrics, linked evidence, optional work, and `incomplete_drafts`). Validate `case-state.json` against `request.json` via `case_state.py check --state case-state.json --request request.json`.
- Route: if local result is complete and community submission was requested (including upfront `auto_submit_sanitized` from Quick Start `<authorizations>`), route to `community_contribution`; if `local_only` or declined, deliver locally (`done`, `next_action=null`).

## Community contribution

Open [the contribution guide](stage-contribute.md) only after routing to `community_contribution`.
