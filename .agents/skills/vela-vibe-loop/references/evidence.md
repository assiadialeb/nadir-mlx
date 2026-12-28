# Evidence block

Use this exact structure in the PR body and in the ticket's
`## Delivery evidence` section. Keep it factual; a reviewer should be able to
check every line by clicking or re-running something.

```markdown
## Delivery evidence — <KEY> @ <short SHA>

**Status:** READY FOR REVIEW | BLOCKED
**Risk:** low | medium | high (<why>)   **Iterations:** <n>/<max>

### Acceptance criteria
| AC | Statement (testable form) | Level | Edge cases | Evidence |
|----|---------------------------|-------|------------|----------|
| AC1 | … | unit | empty input, max size; timezone ruled out (UTC only) | `tests/test_x.py::test_ac1_…` passed (CI run <link> / local junit) |
| AC2 | … | e2e journey | role without the right | `qa-repo` PR <link>, `checkout.spec.ts › pays by card` passed (Spectra release <id>) |

### Gates for <full SHA>
| Gate | Result | Source |
|------|--------|--------|
| Tests / CI | ✅ 214 passed, 0 failed | CI run <link> |
| Spectra CI gate | ✅ passed, 0 failed condition | Spectra CI scan <id> |
| Lint and complexity (spectra-lint) | ✅ quality conditions met | local gate `lint` check (image version) |
| Secrets (spectra-lint) | ✅ 0 new | local gate / Spectra CI scan <id> |
| Dependencies (spectra-lint SCA) | ✅ 0 new ≥ HIGH | … |
| SAST (spectra-lint) | ✅ 0 new ≥ HIGH | … |
| Tests in Spectra | ✅ full: 214 passed, 0 failed / ⚠️ not evaluable (no run received): CI test report / N/A (`qa.test_suites` empty) | Spectra test run <url> |
| Spectra QA | ✅ 0 failed, 0 to investigate / ⚠️ no release yet: CI test report | release <id> |
| Fresh-eyes review | ✅ 2 findings fixed, 1 set aside (reason) / N/A (low risk) | … |
| Extra gates | ✅ nonreg: 0 unexplained diffs / ⚠️ verified locally / ❌ not evaluable | … |
| Conventional Commits | ✅ all branch subjects | local gate `commits` check / `validate_commit_msg.sh` |
| Checked in the running product | ✅ <what, how> / N/A (no user-facing change) | … |

### Needs a human
- <suppression / rotation / threshold / decision, with the exact proposal>

### Not caused by this change (follow-ups)
- <finding, where, proof it pre-exists>
```

Rules:
- One SHA per block. If you push again, write a new block; don't edit old
  results.
- "Verified locally" and "not evaluable" are legitimate results; hiding them is not.
- No secrets, tokens or customer data in the block, even partially masked.
