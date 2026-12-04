# Repository Rules for Coding Agents

These rules apply to the whole repository.

## KNN package boundary

Use faissR for KNN selection, tuning, index construction, search, and
candidate merging. Add new KNN algorithms and backend improvements to
faissR. In fastEmbedR, keep input adaptation, graph packaging, and
embedding code that consumes the returned neighbors. Direct-ID t-SNE
validates a saved KNN graph and computes attraction during optimization.

## Keep the implementation small

- Treat every added line, branch, helper, dependency, and backend route as a
  maintenance cost.
- Search for an existing implementation before adding a new one. Extend the
  existing path when its ownership remains clear.
- When replacing an implementation, remove the replaced path in the same
  change. Do not retain speculative, experimental, or compatibility code.
- Do not add commented-out implementations, one-off benchmark logic, or
  generated build artifacts to the package source.
- Keep benchmark campaigns and publication outputs in `fastEmbedR-extra`, not
  in this package repository.

## No hidden execution paths

- A requested backend must either run or fail explicitly. Never add a silent
  backend, precision, algorithm, or data-conversion fallback.
- Every production route must have a caller, visible result metadata, and a
  focused test. Remove private helpers and native registrations with no caller.
- Do not add aliases unless they preserve a documented public API. Give an
  approved compatibility alias a removal plan and a test.
- Keep backend selection in the existing dispatch layer. Do not reproduce it
  inside an optimizer or preprocessing helper.

## Code limits

- Keep authored lines at 80 columns or fewer.
- Keep R functions at 50 lines or fewer.
- Prefer deletion and simplification over mechanical helper extraction that
  increases total complexity.
- Generated `RcppExports` and Rd files are not hand-edited or style-counted.

## Scope and verification

- Preserve unrelated and uncommitted user changes.
- Add the smallest test that proves the changed behavior and rejects fallback.
- Run `Rscript tools/check_source_style.R` and the relevant package tests.
- Do not commit, push, publish, or clean user files without explicit approval.

## Mandatory HPC GPU policy

Before preparing, submitting, retrying or monitoring HPC/GPU work, read:
/Users/stefano/Documents/ChatGPT/Development Coordinator/docs/hpc-gpu-policy.md

- UCT HPC GPU work is paused until explicit user lifting AND HPC
  administrator approval. This includes retries, resumes, pilots, held
  controllers and CPU jobs/automations that can submit GPU descendants.
- On timeout, cancellation, abnormal exit or uncertain cleanup, fail the
  entire GPU bundle. Never launch its next GPU case, scorer or retry.
- Queue disappearance or a successful kill is not cleanup proof. Verify
  owned descendants/job steps and assigned GPU contexts with bounded
  checks; unknown cleanup means stop and escalate to administrators.
- Use finite shutdown/verification waits and bounded work units with
  atomic checkpoints before the scheduler deadline. Respect GPU allocations.
- Validate lifecycle failure cases on Chiamaka within approved scope first;
  its single GPU does not qualify multi-GPU or exact HPC shutdown behavior.
- Preserve active-job scripts, evidence and existing work. Do not reset GPUs
  or reboot nodes. Source/job changes still require explicit approval.
