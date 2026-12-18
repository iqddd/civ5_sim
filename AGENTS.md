## Required reading

- Read `docs/README.md` before starting work, then read the relevant documents linked there. It is the entry point for current contracts, operating procedures, and experiment history.
- Before drafting an RL experiment protocol, read `docs/experiment-ledger.md`, `docs/rl-architecture.md`, and `docs/rl-operations.md` in full and bring each up to date within its scope. If the protocol is supplied, do this before the first implementation or execution step. For a separate analysis of existing results, do this before interpreting the evidence. After completing the experiment or analysis, reread all three in full and update each within its scope before reporting conclusions.
- Before launching, inspecting, pausing, resuming, auditing, or packaging any local or remote RL run (including after context truncation), read `docs/rl-operations.md` directly and follow its CLI sequences instead of re-deriving workflows from source code.
- For `$learn`, `/learn` in a message, or “запомни для проекта”, follow the [project learning skill](.agents/skills/learn/SKILL.md). If a correction recurs, offer a scoped edit through that skill during the current work.

## RL research direction

- The first intermediate objective is to explore how far memory learned from public observations and executed actions can replace hand-coded scouting history (last-known enemy contacts, previously seen cells, and time since visibility).
- The second intermediate objective is 75% wins against CPv2.06 (384/512 on Development).
- The long-term goal is a strong combat policy across opponents.
- In exploratory RL protocols, specify the question, comparisons, and measurements in advance. After reviewing the results, choose the next experiment by its expected value given the time, compute, and alternatives. A weak or negative result applies to the tested variant. Consider continuing a branch when it opens a specific possibility worth testing.
- Use a scientific metric as an automatic cutoff only when there is a concrete reason that crossing that boundary changes the resource decision. Confidence intervals describe uncertainty in the measured effect. Apply the established rules for technical validity and champion promotion separately.
- When starting or resuming RL research, including after compaction, recover the goal above, the closest prior result in `docs/experiment-ledger.md`, and the [principles for interpreting comparisons](docs/rl-architecture.md#rl-comparison-inference). Carry the outstanding decision across handoffs.
- Before proposing a diagnostic, identify the decision its result could change and what earlier evidence leaves unresolved. When reporting, say which next step the evidence supports, including when to stop or when the result is inconclusive. Keep these notes with the existing experiment record.

## Documentation policy

- `docs/` is the durable reference for how the project works and how to operate it: current contracts, architecture, reusable procedures, a compact experiment ledger, and an optimization changelog. It is not a workspace for generated reports, run logs, debugging diaries, or scratch plans.
- Update the relevant existing document when behavior changes. Rewrite the affected rule in place; do not accumulate dated updates or version appendices that contradict earlier text.
- Keep CLI documentation focused on user-controlled options and observable behavior. Put allocator/buffer internals, IPC/shared-memory mechanics, internal signatures, and malformed-input edge cases in nearby Python docstrings/comments. Keep scientific contracts in the architecture reference.
- Write code comments and docstrings in English. Keep agent-only instructions concise, in English, in `AGENTS.md` rather than user documentation.
- Describe current behavior in reference/CLI documentation; omit refactoring narratives and comparisons with superseded implementations.
- Before creating a document, check whether its content belongs in an existing reference. Add a separate document only for a distinct, durable purpose; avoid duplicate descriptions and one document per run or investigation.
- Follow the ledger routing in `docs/README.md`. Update the champion and environment tables when a model is promoted or a benchmark changes. Record full training runs chronologically under their parent model, with the starting checkpoint, selected milestone or peak, opponent, score perspective, and paired win difference with its interval when available. Link a qualifying pilot from the full run’s row. Record standalone pilots, offline probes, and constructed decision forks in the relevant campaign dossier, with the result, its limits, and the decision it supports. Keep deployment logs, audits, and detailed telemetry in `artifacts/`. Record reusable performance findings in `docs/optimization-changelog.md`.
- Use `docs/archive/` only for historical protocols or investigations worth retaining for reproducibility or provenance. Archiving is not a reason to preserve every scratch note. Clearly distinguish proposals, completed runs, and unverified historical claims.
- Before moving documentation, check configuration, code, test, and Markdown references to its path and anchors. Preserve required input paths unless their consumers are deliberately updated; do not rewrite frozen passports or source archives to accommodate a move.
- Keep the Russian routing table in `docs/README.md` current when adding, moving, or retiring documents. List the task, canonical reference, code or CLI, and scope.

## Artifacts, tooling roles, and temporary scripts

- Before transferring large collections of JSON files, pack them into a 7z archive using PPMd, a 256 MiB dictionary, word size/order 32, and 4 GiB solid blocks (`-t7z -m0=PPMd:mem=256m:o=32 -ms=4g`). Transfer the archive, then extract and verify original paths and SHA-256 hashes at the destination. See `docs/rl-operations.md`; do not assume the existing mirror transport compresses or extracts archives automatically.
- `artifacts/` is only for data, checkpoints, logs, JSON metrics, plots, and Markdown reports. It is an output/evidence directory, not a source-code directory.
- Do not create `.py` files or other executable helpers under `artifacts/`, including experiment-specific audit, benchmark, packaging, or reporting scripts. Existing historical scripts do not justify adding more; do not alter frozen evidence merely to enforce this layout.
- Code compatibility is Git-based: commit code before training/collection, and resume in a clean checkout at the recorded execution commit. Preparation does not bind the execution revision. Preserve execution.json together with ignored run artifacts; Git does not restore checkpoints, Adam/RNG, cursors, datasets or budgets.
- Parent checkpoints and completed datasets are reusable inputs across code refactors. Validate their bytes, formats and model/optimizer compatibility, not the producer's source tree or full environment. Do not rewrite historical artifacts or add per-refactor SHA allowlists. Source archives are optional historical evidence, not execution prerequisites.
- Derived cache keys use explicit format/algorithm versions. Bump these for changed tensor/evaluation semantics, not for formatting, module moves or docstrings. Keep measured reporting/operational code separate from training logic for clarity, without using file placement as a compatibility boundary.
- Exploratory diagnostics, trace parsers, ad-hoc benchmarks, and one-off experiment helpers may live freely in `.tmp/`. Assume `.tmp/` can be cleared at any time: no durable workflow, resume path, or reproducibility claim may depend on its contents, and final data or reports belong in `artifacts/`.
- When a diagnostic, benchmark, audit, packaging, or reporting workflow becomes repeatable across runs, promote it to a subcommand of an appropriate CLI in `tools/` (extending an existing CLI rather than creating per-run scripts) backed by passport-excluded modules instead of accumulating permanent scripts in `.tmp/`.

## Testing policy

This is a single-developer research project. Prioritize experiment progress and clear implementation over comprehensive test coverage. Accept reasonable risk; do not apply production or enterprise testing standards by default.

- For routine changes, run the affected workflow or an existing relevant test. Do not automatically add new tests.
- Add tests primarily for silent correctness failures that could invalidate experiments: incorrect learning math, hidden-information leakage, cross-episode state contamination, or broken reproducibility.
- A failure that immediately produces a clear traceback usually does not need a separate test.
- Add regression tests for bugs that were costly to diagnose and are likely to recur.
- Test meaningful outcomes, not internal call sequences, module layout, thin wrappers, or implementation details.
- Do not preserve legacy compatibility unless explicitly required.
- Prefer a few focused checks over extensive fixtures, mocks, edge-case matrices, or duplicated coverage.
- Run checks relevant to the change. Reserve full-suite runs for broad changes; do not repeat successful checks without a concrete reason.
- Do not expand the task into test infrastructure work or unrelated test cleanup.

Before adding a test, identify the specific failure it catches and why a normal run or existing check would miss it. If the benefit is marginal, skip it.

## Waiting policy for long training runs

- After launching or resuming a long local or remote training run, use short checks until at least 2–3 accepted optimizer steps confirm that training is progressing.
- Once progress is confirmed, switch to interruptible 15-minute waits between status checks. Do not use frequent polling during stable training unless the user requests it or a known deadline or failure requires an earlier check.
- User messages interrupt the wait: handle the request, then resume the monitoring cadence unless the user changes it. Waiting or interrupting a wait must not stop the training process.

## GPU utilization policy

- During sustained iterative data processing on the GPU, target GPU Core Load of at least 60%, averaged over 60 seconds within that iterative phase. Use NVIDIA NVML or an equivalent hardware metric; do not use Windows WDDM GPU D3D Usage as a substitute.
- Treat NVML GPU Core Load >= 60% as necessary, not sufficient: a single-SM or serialized kernel (notably PyTorch deterministic sorted indexing_backward on high-fan-in gathers under 	orch.use_deterministic_algorithms(True)) can hold NVML Core Load near 100% while leaving most SMs idle and GPU power (% TDP) anomalously low. Cross-check Core Load against GPU power (% TDP), step wall time relative to model arithmetic, and a short Kineto kernel trace (	op_kernels) whenever verifying new or modified GPU code.
- Identify bottlenecks from profiler/kernel traces, never from guesswork or component counts alone.
- If the 60-second average is below 60%, investigate bottlenecks and optimization options. Continuing below this target requires an explicit, evidence-based explanation.

## Vast.ai machine selection

- Reserve RTX 5090 rentals for full-scale training. Run standalone pilots, profiling, and reproducibility checks locally or on the Vast debug profile.

- Unless explicitly agreed otherwise, search and prepare two parallel candidates (`--parallel 2`) when creating a Vast.ai instance. Use the project rental defaults in `tools/remote_rl.py rent` for the requested profile; explicit per-rental options take precedence. Follow the remote packaging, tuning, launch, and pull command sequence in `docs/rl-operations.md`.
- For tasks requiring a CPU-bound phase (for example, PPO simulator collection), future Vast.ai candidates must additionally satisfy `cpu_cores_effective * (100 * PassMark Single Thread / 2067) >= 1250`, using the offer's available logical CPU allocation, not the processor's total core count. Do not apply this filter to BC training alone; determine applicability from the planned phases, not merely the runner name. Use the machine-readable CPU reference in `configs/vast-cpu-ratings.json`; look up missing models in PassMark Single Thread and extend that reference before selecting them. This CPU filter does not replace the other agreed rental filters or authorize a rental.

## Experiment planning and pre-launch checks

- Preparation or diagnostic authorization does not authorize a full experiment. Treat `resume` as execution of the remaining scientific phases, not a read-only check.
- When proposing a new model component, state its expected computational cost and simpler alternatives.
- When the only question is runtime or cost, estimate it online from the first completed blocks of the production run.
- Keep local pre-launch benchmarks short: measure warmup plus a handful of steps and a short Kineto trace (e.g., --warmup 3 --steps 5 --trace-steps 3) rather than hundreds of steps.
- Before starting a full local or remote run, calculate steps_per_epoch * target_gpu_step_seconds * planned_epochs (or total planned updates) and compare it against 	raining_seconds. If the planned training volume does not fit within the time limit, report the numbers before launching rather than after.
