# Triage: what to do with each red item

For every failing item, decide one of three outcomes and record it:

- **FIX** — caused by the change (or in a file it touched and cheap to fix
  safely); fix the root cause.
- **NEEDS HUMAN** — the right answer is a suppression, a threshold change, a
  rotation, a product decision or a design trade-off. Propose it; don't do it.
- **NOT OURS** — pre-existing, proven by the baseline (same fingerprint /
  same issue before the change). List it as a follow-up; don't fix it in
  this PR unless it is ≥ HIGH in a touched file and the fix is small.

Order: secrets → failing tests → new CRITICAL/HIGH security → reliability →
missing criterion or edge-case tests → coverage → MEDIUM/LOW → style.

## Secrets (gitleaks, Spectra `secrets` findings)
1. Is it a real credential? Fake values in test fixtures that exist to test a
   scanner (`fixtures/**/vuln_*`) are intentional: NEEDS HUMAN (propose a
   `.gitleaksignore` fingerprint entry with justification).
2. Real, and not yet committed: remove it, read it from config/env, add a
   placeholder in `.env.example`.
3. Real and already in history (any branch pushed): NEEDS HUMAN — it must be
   **rotated**; removing it from the file is not enough. Still remove it from
   the code in your change. Agent instruction files (`.cursor/rules`,
   `AGENTS.md`, `CLAUDE.md`) count: they are read by every agent and sent to
   models, so a key there is exposed.

## Failing tests
- Read the failure (with `qa.test_suites`, the trace is in Spectra:
  `spectra_list_qa_test_run_failures`); reproduce locally with the narrowest
  command.
- Your change broke it → fix the code, not the test, unless the test asserts
  behaviour the ticket deliberately changes (then update it and say which AC
  justifies it).
- Fails on base too → NOT OURS; confirm by running it on the base commit.
  Spectra's `on_main` is a hint, not the proof.
- Flaky (passes on rerun without changes) → note it; don't hide it.

## Dependency vulnerabilities (trivy / Spectra SCA)
- Fixed version is in the description. Upgrade to the lowest version fixing
  all advisories for that package; check the changelog for breaking changes;
  run the full test suite.
- No fixed version, or upgrade breaks things → NEEDS HUMAN with a reachability
  note (is the vulnerable function used?).
- A new dependency you added that carries a known HIGH/CRITICAL → pick another
  version or library.

## SAST (opengrep / Spectra `sast` findings)
- Fix the pattern (parameterised queries, list-arg subprocess, escaping,
  safe deserialisation). Don't rename variables to dodge a rule.
- Believed false positive → NEEDS HUMAN with the reasoning and the exact
  suppression comment you propose.

## IaC / cloud / images (trivy misconfig, Spectra `cloud` and `image` findings)
- Infra is high-risk: fix only if the ticket is about this infra; otherwise
  list it. Never relax an IAM/MFA/encryption control to pass.

## Quality conditions (Spectra `quality` findings, extra analysers)
- New reliability or security issues on new code: fix each.
- Coverage below threshold: add meaningful tests for the added lines
  (asserting behaviour, not just executing code). Don't add coverage
  exclusions.
- Duplication: extract the shared code.
- Accessibility rules in templates: fix them properly (real interactive
  elements, required ARIA attributes, labels).

## Criteria not really proven
- A criterion whose only test is at a lower level than chosen at intake
  (a template test for a journey), or whose edge cases were neither tested
  nor ruled out: add the missing test, or say in the handoff why not.

## Complexity / lint
- Function over the complexity limit of the repository (≤ 15 unless its rules
  say otherwise): split by responsibility; keep behaviour identical; tests
  must still pass.

## When nothing converges
If the same items stay red after two iterations, stop. In the handoff explain
what you tried, why it didn't work, and what decision is needed.
