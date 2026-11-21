# SkillOpt trainer provenance

`trainer.py` is derived from `skillopt/engine/trainer.py` in
[microsoft/SkillOpt](https://github.com/microsoft/SkillOpt), commit
`1a44050fc53aa4938a7a3927b6cca550491bfe51` (2026-10-18). The MIT license is
included in `LICENSE`. The rest of the optimizer and model dispatcher are
imported from that exact installed upstream revision.

`trainer.patch` records the complete local diff. Local changes are limited to:

- Optional observation hooks after durable baseline, step, slow-update, and
  epoch commits; measurement results are not returned to the optimizer.
- Atomic generation snapshots of current/best skill, history, validation
  cache, scheduler state, rejected-edit buffer, and epoch-boundary progress.
- Restore numeric zero scores without converting them to uninitialized scores.
- Skip completed earlier epochs rather than reapplying their slow guidance.
- Preserve the pre-slow epoch skill for an interrupted slow/meta boundary.
- Initialize the empty slow field before baseline, so epoch-one bookkeeping
  does not change the target prompt without measurement.
- Keep the original learning-rate horizon when a run is extended.
- Advance decay by attempted optimization steps, including empty-patch steps,
  and use the configured minimum budget for all additional epochs.
- Re-raise optimizer errors captured by the strict transport when upstream
  helpers otherwise swallow them.
- Redact generic and role-specific API credentials from saved configuration.
- Fit slow/meta comparison evidence through the HARP adapter's bounded view,
  preserving all sampled questions, paired outcomes, skills, and final answers.
- Support an optional majority-of-holdouts gate for both fast and slow edits.
  Preserve per-item validation correctness in the checkpoint so repeat
  candidates and resumed runs can reuse it for paired regression measurement.
- Allow the opt-in `majority_pooled` strategy to require a strict increase in
  total validation correct answers alongside holdout agreement. Its fixed
  stratified partitions and protocol are owned by the project integration.
- Under the opt-in v4 edit guard, check merged edits before ranking, make at
  most one model-authored repair request, and report unchanged candidates as
  `skip_no_change` without a validation evaluation. Protected sections retain
  the upstream edit restrictions; blocked edits are never converted locally.
- Under opt-in grounded slow updates, use project-owned structured requests
  with training answers and references. Fit, save, and transmit identical
  optimizer messages, preserve correct answers during reference compaction,
  and render only applicability/procedure/check fields into the target skill.
  Explicit keep decisions do not change the current guidance or run validation.

The adapter continues to use upstream analyst functions and patch schemas.
It adds token-aware evidence packing, deterministic patch ordering, and
explicit errors for unusable optimizer responses. Transport caching and
experiment reporting are project-owned modules outside the vendored trainer.
The v3 integration also validates decoded optimizer text, cached patches, skill
snapshots, and meta memory for control characters. Transport-level, versioned
HARP guidance is included in token budgets and requests; strict JSON extraction
rejects ambiguous repairs. These changes do not modify the pinned trainer or
its patch, and v1/v2 checkpoints cannot be upgraded into corrected runs.

`error_aware_regeneration_v1` adds a transport-only corrective request after
invalid optimizer output, including the latest archived failure on resume.
Corrective requests retain original evidence, carry safely escaped diagnostics,
and use the existing bounded invalid-response retry budget. They must pass the
same validators before caching. There are no heuristic mathematical repairs or
changes to the trainer/gate. A source-hash-checked pre-recovery v3 continuation
records adoption separately without rewriting its original configuration;
reporting separates these continuations from runs using recovery from the start.

`error_aware_regeneration_v2_json_diagnostics` retains strict extraction while
reporting exact JSON decoder locations and focused excerpts, including for
previously archived generic failures. Corrective prompts cover missing quotes
and escaped newlines as well as LaTeX escaping. Known v1 recovery runs can
continue through a new immutable adoption record; both policy transitions are
preserved for reporting. The trainer and its provenance patch remain unchanged.

`error_aware_regeneration_v3_constrained_json` adds vLLM grammar constraints to
corrective optimizer requests and an endpoint capability preflight. The grammar
constrains JSON serialization/control encodings without a semantic edit filter.
CPU tests compile it with XGrammar 0.1.25 and check real matcher acceptance,
including malformed LaTeX escapes and missing quotes. Known v2 continuations
append a third immutable policy record; all earlier settings and records remain.

To update upstream, review the paper/code protocol, change the dependency pin,
regenerate this diff from the pristine upstream trainer, and rerun the
interruption, extension, and data-isolation tests. Do not replace the pin with
an unversioned branch or an arbitrary PyPI version.
