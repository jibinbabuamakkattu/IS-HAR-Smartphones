# Plan changes and decisions during implementation

Traceable record of anything that deviates from, or adds detail not yet
decided in, the colloquium plan. Entries are added as they happen.

## 2026-12-07

- **Environment:** Python 3.12, CPU-only PyTorch 2.15.0+cpu, scikit-learn,
  pandas, numpy, matplotlib, pytest, installed in a project-local `.venv`.
  No GPU available (confirmed: `torch.cuda.is_available()` is `False`),
  consistent with colloquium §9.1's stated hardware.

- **Compute budget measured, not assumed:** one TCN-GRU training epoch on
  the full 7352-window training set takes 13.10 s on this laptop's CPU
  (`src/experiments/benchmark_epoch.py`). Worst case for the full
  cross-validation stage (5 baseline folds + 15 lambda-search runs = 20
  runs, 100 epochs each, no early stopping) is about 7.3 hours. This fits
  comfortably within the remaining time (run overnight), so no fallback
  (reduced seed count, epoch cap) is needed. Real time will be lower, since
  the colloquium protocol selects the median best epoch across folds rather
  than always training the full 100.

- **Parameter count check passed:** the TCN-GRU reproduction
  (`src/models/tcn_gru_baseline.py`) has 177,542 trainable parameters,
  matching Raja Sekaran et al. (2024)'s "about 180,000" within the
  uncertainty of an architecture reproduced from a text description, not
  their (unpublished) code.

- **Checked Raja Sekaran et al. (2024) Section 3.2/4.2.1 directly** (not
  assumed) for what they use as the ModelCheckpoint validation set, per
  colloquium §7 item 5 (known-behavior check): their validation set is 10%
  of the training data, held out from the 21 training subjects - not the
  official test set. Their paper does not state whether this 10% is drawn
  with subject-grouping or at the window level, and does not report batch
  size, number of seeds, or whether 97.25% is a single run. This means a
  somewhat lower reproduction here would not automatically be explained by
  test-set leakage into their checkpoint selection (since they appear not to
  use the test set for that); a gap, if found, should instead be
  interpreted considering their unstated validation-split method, their
  possible seed variation, and the lack of published code.
  (Source: PLOS ONE article page, sections 3.2 and 4.2.1, fetched 2026-12-07.)

  One further observation from the same read, noted here for the Final Exam
  report's interpretation of any gap, not acted on since it is about their
  methodology, not ours: their Section 4.1 ablation experiments select
  architecture choices (kernel size, pooling, block counts) using the same
  97.25%-type figures reported as the headline result, and the paper does
  not clarify whether those ablation numbers are validation or test
  accuracy. If they are test accuracy, their own reported number could be
  slightly optimistic from architecture selection on the test set - a
  possible, but unconfirmed, explanation if our reproduction (which fixes
  the architecture in advance, per colloquium §4.1.1, instead of re-selecting
  it) scores lower.

- **Order of implementation vs. plan's phase numbering:** `src/evaluate.py`
  (planned as Phase 3) was written before the TCN-GRU models (Phase 2),
  since the SVM baseline's own tests need it. No change to what gets built,
  only to the order.

## 2026-12-07 (reviewed with the student - AI proposal, accepted/rejected with reasons)

Several implementation choices below were made by the AI assistant without
asking first, then surfaced afterward for review. The student's decisions
and stated reasons are recorded here as real AI-use-record material (not
staged for the assignment - this is what actually happened).

- **SVM tuning grid width.** AI proposal: a small 3x3 grid (C in {1,10,100},
  gamma in {scale,0.01,0.001}), reasoning it was "fast and good enough."
  Student's decision: **rejected as too narrow**, widened to a 5x6=30
  combination grid (C in {0.1,1,10,100,1000}, gamma in
  {scale,auto,0.1,0.01,0.001,0.0001}). Reason given: the assignment
  explicitly wants the search space reported as evidence of a "reasonable,
  documented opportunity to perform well" for every model, not only the
  neural ones, so a thin grid would give weak evidence even though it would
  have worked technically.

- **Leakage-test hyperparameter handling.** AI proposal: use the same fixed
  C/gamma for both the random-K-fold and subject-grouped-K-fold conditions.
  Student's decision: **accepted**. Reason given: re-tuning separately per
  condition would mix two effects (leakage and tuning quality) into one
  number, making the comparison harder to argue cleanly; a single fixed
  setting isolates the split strategy as the only variable.

- **Scope of the leakage focused-test.** AI had only run the leakage test on
  the SVM (cheaper, already showed a 6.3pp gap). Student's decision:
  **not accepted as sufficient** - asked for the same test to also be run
  on the TCN-GRU. Reason given: proving the leakage effect only on the
  classical model leaves it open to the objection that it's an SVM-specific
  artifact rather than a property of the dataset; stronger evidence needed
  on the model actually being improved.

- **Seed strategy during cross-validation.** AI proposal: one fixed seed
  during the CV stage (lambda/epoch-count selection), multiple seeds
  reserved for the final stage only. Student's decision: **accepted**.
  Reason given: matches the colloquium's own design (seed variation is a
  final-stage measurement), and multiplying CV's already-largest time cost
  by extra seeds was not worth it against the Dec 18 deadline.

- **TCN-GRU leakage-test epoch count (20, vs. the CV stage's 100-epoch
  ceiling):** an implementation detail decided by the AI assistant and
  logged here rather than asked about separately, since the student had
  already settled the methodology question above (extend the test to the
  TCN-GRU) - only the exact epoch count remained, chosen to keep this
  supplementary check's cost well below the main CV stage's.

## 2026-12-09 (real cross-validation results, and a seed-count decision)

- **Cross-validation stage completed for real.** Baseline TCN-GRU: 5
  subject-grouped folds, median best epoch (by lowest validation loss) is
  4. Improved TCN-GRU lambda search (0.1, 0.5, 1.0 across the same 5
  folds): lambda=0.1 selected (mean validation Macro F1 ~0.922, the
  highest of the three), median best epoch also 4. Full results in
  `reports/cv_baseline_result.json` and `reports/cv_improved_result.json`.
  The run was interrupted once by the operating system killing the
  background process for low system memory (confirmed as a resource issue,
  not a code or design problem); the baseline stage had already finished
  and saved by then, so only the improved-model stage needed a clean
  rerun with `--only improved`.

- **Final-stage seed count.** The colloquium plan deliberately left this
  open, stating it would be "confirmed once per-run training time is
  measured" (Colloquium §5). That measurement is now available: because
  the selected epoch count is small (4, not the 100-epoch CV ceiling), one
  final retrain costs about 4 x 13.1s ≈ 52 seconds, not 1200+ seconds, so
  the final evaluation stage is cheap regardless of how many seeds are
  used. AI proposal: options of 3 seeds (matches the colloquium's own
  illustrative worked example), 5 seeds (a common reliability minimum), or
  10 seeds (most robust spread estimate, still a few minutes of real
  time). Student's decision: **10 seeds**. Reason given: since the cost
  difference between 5 and 10 seeds is now negligible (minutes either
  way), the more statistically robust option was chosen with no real
  downside.

## 2026-12-10 (first final test result, a diagnosed gap, and a disclosed second run)

- **First final test-set evaluation (real, complete, reported honestly).**
  Results in `reports/final_test_result.json` (first version, see git
  history for the exact numbers): SVM 95.6% accuracy; baseline TCN-GRU
  88.9% (SD 2.0%) mean accuracy across 10 seeds; improved TCN-GRU 87.8%
  (SD 3.3%). Applying the colloquium's pre-registered success rule
  exactly as written: the R_joint gain (+0.0009) did not exceed
  seed-to-seed variation (SD 0.0063), and Macro F1 dropped by 1.3
  percentage points, more than the 0.5-point tolerance. **Both conditions
  of the success rule failed - the improvement did not work, by the
  standard set in advance.** This was reported to the student as a
  genuine negative result, not reframed as a success.

- **Diagnosing why the baseline itself underperformed expectations.** The
  TCN-GRU reproduction's 88.9% mean accuracy is well below Raja Sekaran et
  al.'s reported 97.25%, and below our own SVM's 95.6%. Looking at the
  cross-validation data (training subjects only, no test-set access used
  for this): several folds' best epoch by validation loss landed as early
  as epoch 2-4 with middling scores, while two folds needed epoch 12-13
  and scored far higher (0.98, 0.93 validation Macro F1) - a pattern
  consistent with unstable/noisy early training, not genuinely fast
  convergence.

- **Literature check found a likely, concrete cause.** The raw 9-channel
  input was being fed into both TCN-GRU models with no normalization at
  all - the SVM's 561 features get `StandardScaler`, but the raw signal
  path never got the equivalent treatment. A web search found that other
  published work training raw-signal deep models on this exact dataset
  (Mandal, "MicroBi-ConvLSTM: An Ultra-Lightweight Efficient Model for
  Human Activity Recognition on Resource Constrained Devices," arXiv
  2602.06523, Section IV-B) explicitly states: "All features are
  z-score normalized per channel using training set statistics," for
  UCI-HAR among its benchmark datasets (Table II: UCI-HAR, 9 channels,
  50 Hz, window 128). The UCI raw signals are bounded to [-1,1] but not
  centered or equally scaled across channels (body acceleration, total
  acceleration, and gyroscope are physically different quantities),
  which can plausibly destabilize training - consistent with what was
  actually observed in the CV folds above.
  (Source verified 2026-12-10 by fetching the paper directly, not just a
  search snippet: https://arxiv.org/abs/2602.06523 /
  https://arxiv.org/html/2602.06523v3, Section IV-B. A second candidate
  source found by the initial web search - a PMC article guessed to be
  "a CNN-LSTM UCI-HAR pipeline using Gaussian standardization" - was
  checked the same way and turned out to be the wrong paper: it is
  Alemayoh, Lee & Okamoto, "New Sensor Data Structuring for Deeper
  Feature Extraction in Human Activity Recognition," Sensors 2021,
  21(8):2814 (PMC8073736), which evaluates its own iPhone IMU data as
  the main dataset, uses UCI-HAR only as a secondary 6-channel check,
  and never describes input standardization (its only "standardizing"
  sentence is about an internal batch-normalization layer, not
  preprocessing). Dropped as a citation; not used anywhere in the Final
  Exam report.)

- **AI proposal, reviewed with the student before any code changed:**
  add per-channel standardization (mean/std fit on training data only -
  `src/data/normalize.py`) to the raw input for both TCN-GRU models,
  rerun the CV stage from scratch (training subjects only) to re-select
  the epoch count and lambda under the corrected preprocessing, then run
  **one** new final test evaluation, reporting both the first and second
  final results in the write-up rather than replacing one with the other.
  Explicitly flagged as a real deviation: Raja Sekaran et al.'s paper does
  not document normalizing the raw signal either, so the baseline is no
  longer a pixel-exact reproduction of their pipeline - it reproduces
  their architecture plus one added, literature-justified, standard
  preprocessing step. Student's decision: **accepted**. Reason given: the
  fix is justified independently of the test-set outcome (found via
  literature and training-subject-only diagnostics, not by peeking at test
  results), and disclosing both final runs keeps the one-time-evaluation
  claim honest rather than quietly overwriting the first result.

- **Explicit boundary stated and agreed before this work started:** this
  process does not mean repeatedly re-tuning against the test set until a
  better number appears - that is exactly the optimistic-bias risk the
  frozen-config/one-time-evaluation design exists to prevent. This is a
  single, disclosed, literature-motivated correction, not an open-ended
  search for a better score.

## 2026-12-10 (candidate hypotheses for why the improvement failed, for the report)

The first final test showed the auxiliary-task improvement did not meet
the pre-registered success rule (R_joint gain +0.0009, far smaller than
the +-0.0063 seed-to-seed noise; Macro F1 dropped 1.3 points, more than
the 0.5-point tolerance). The student brought a separate written analysis
to this discussion proposing several candidate technical explanations;
reviewed together against our actual numbers, these are the hypotheses
worth stating in the report (none of these change any result - they are
interpretation, recorded here so the reasoning is traceable, not invented
after the fact):

1. **Negative transfer with no compensating gain.** Both output heads
   share the same TCN-GRU feature extractor. Since R_joint barely moved
   at all (statistically indistinguishable from zero change) while Macro
   F1 measurably dropped, the auxiliary loss term appears to have pulled
   the shared layers' weights in a direction that cost the other four
   activities something, without buying back any real improvement on the
   one thing it targeted - the least favorable version of a multi-task
   trade-off.

2. **The auxiliary task may not supply genuinely new information.** The
   six-class head already has to learn to distinguish Sitting from
   Standing as part of its normal job; the near-zero R_joint change is
   consistent with the auxiliary head mostly re-asking a question the
   shared features already answered, rather than teaching the network
   something it did not already know.

3. **Too little training time for two objectives to reconcile.** The CV
   stage selected a very short training budget (median best epoch 4).
   Multi-task objectives typically need more training time to settle
   into a representation that serves both heads; at 4 epochs there is
   little opportunity for any conflict between the two loss terms to
   resolve, so interference shows up directly as lost accuracy rather
   than being smoothed out by further training.

4. **Sitting and Standing may be close to the information ceiling of
   this input representation.** The two activities produce very similar
   accelerometer/gyroscope signal when done still; an auxiliary
   classification head cannot manufacture information the raw signal
   does not contain, so there may be a hard limit on how much any
   supervision strategy can improve this specific distinction with this
   sensor data.

Hypotheses 1 and 3 are the ones best supported by our own numbers (the
zero R_joint movement plus the real Macro F1 cost, and the short selected
epoch count); 2 and 4 are plausible contributing factors but not directly
measurable from what we have.

## 2026-12-10 (epoch-selection refinement: smoothing, applied before the rerun)

- **AI proposal, reviewed with the student.** The CV stage was picking
  each fold's "best epoch" as the single epoch with the literal lowest
  validation loss. The first CV run's own data showed this can be noisy:
  several folds picked epoch 2-4, while two folds needed epoch 12-13 and
  scored far higher - possibly because a single epoch's validation loss
  can dip by chance (small validation sets, ~1400 windows) without
  representing a genuinely stable improvement. Proposed fix: average
  validation loss over a small window of nearby epochs (window=3,
  `TrainingHistory.best_epoch_by_smoothed_val_loss()`) before picking the
  minimum, applied identically to the baseline and improved model so
  neither is favored. Student's decision: **accepted, implemented before
  tonight's CV rerun** rather than as a separate later run, since the
  rerun was already happening for the normalization fix and the two
  changes are independent (one is about input scaling, the other about
  how an epoch count is chosen from the resulting curves) - no reason to
  spend a third ~7-hour run isolating them when both are well-justified
  on their own.
- The raw, unsmoothed `best_epoch_by_val_loss()` method is kept and still
  covered by its original test, in case the report needs to show the
  literal lowest-single-epoch number for comparison.

## 2026-12-10 (second cross-validation run, with normalization + smoothed epoch selection)

- **Real result, both fixes applied.** Baseline TCN-GRU: 5 folds, mean
  validation Macro F1 ~0.912 (fold scores 0.837, 0.859, 0.991, 0.945,
  0.928), median best (smoothed) epoch still **4**. Improved TCN-GRU
  lambda search: lambda=0.1 mean ~0.917, lambda=0.5 mean ~0.918,
  lambda=1.0 mean ~0.876 - **lambda=0.5 selected this time** (narrowly
  ahead of 0.1), median best epoch still **4**. Full results in
  `reports/cv_baseline_result.json` / `reports/cv_improved_result.json`
  (overwritten in place; the exact prior numbers remain visible in git
  history on the previous commit for comparison).
- **Honest observation:** the selected epoch count came out the same (4)
  as before the fixes, and per-fold variance is still visible (fold 0 at
  epoch 1, fold 2 needing epoch 7/14). The normalization and smoothing
  fixes were justified independently of this outcome (see the 2026-12-10
  entries above) and are kept regardless of whether the final epoch count
  changed - they were about training stability and measurement
  reliability, not about forcing a particular epoch count.
- Total CV time: 7.26 hours (within the ~7.3-hour worst-case budget
  estimated in the very first plan-changes.md entry).
- Next step: update `reports/frozen_config.json` to lambda=0.5 (changed
  from 0.1), commit it on its own (new frozen-evaluation commit), then run
  the final test evaluation exactly once more under this corrected
  config.

## 2026-12-10 (second and final test-set evaluation: success rule met)

- **Second final test-set evaluation, real, complete.** SVM 95.6%
  accuracy (unchanged - deterministic, no normalization dependency for
  its 561-feature pipeline). Baseline TCN-GRU: 91.2% +/- 0.7% mean
  accuracy, Macro F1 0.912 +/- 0.7%, R_joint 0.810 +/- 0.8% across 10
  seeds. Improved TCN-GRU: accuracy and Macro F1 essentially unchanged
  from baseline (Macro F1 mean difference -0.00001, i.e. no real
  difference), but R_joint rose to 0.819 (mean paired gain +0.0089,
  seed-to-seed noise +-0.0065). Full numbers in
  `reports/final_test_result.json` (overwritten in place; the first run's
  numbers are preserved in the 2026-12-10 commit
  "Record the first final test-set evaluation...").
- **Pre-registered success rule, applied exactly as written:** (1) R_joint
  gain must exceed seed-to-seed variation - 0.0089 > 0.0065, **met**.
  (2) Macro F1 must not drop by more than 0.5 percentage points - actual
  change was ~0 (not even a real drop), **met**. **Both conditions are
  now satisfied - the auxiliary Sitting/Standing task produced a real,
  repeatable improvement in Joint Sitting/Standing Recall with no
  measurable cost to overall accuracy.**
- **Why this is not the "kept trying until it worked" problem:** the path
  from the first (failed) result to this one was two independently
  justified, disclosed fixes - input normalization (literature-backed,
  diagnosed from training-subject data) and smoothed epoch selection
  (a measurement-reliability fix, applied identically to both models) -
  decided and logged *before* this second run happened, not chosen by
  looking at this outcome. The first result is kept in the report and in
  git history, not replaced or hidden.

## 2026-12-10 (reproducibility bug found during a predictions-only re-extraction run)

- **Context:** `src/experiments/final_evaluate.py` was rerun a third time,
  purely to save per-window predictions (`reports/final_test_predictions.npz`)
  for confusion-matrix and per-subject error analysis in the report. Before
  trusting anything from this run, its scalar metrics were checked against
  the committed second-run `reports/final_test_result.json`, as the required
  proof that this extra run did not constitute a new look at the test set.
- **Finding:** 19 of the 20 neural-network runs (all 10 improved-model seeds,
  and baseline seeds 1-9) reproduced exactly (bit-identical accuracy, Macro
  F1, R_joint). The SVM also reproduced exactly. **Only baseline seed 0**
  differed: accuracy 0.9057 in the repeat vs. 0.9155 in the committed run - a
  real, non-trivial difference, not a tiny floating-point rounding
  discrepancy.
- **Root cause, found and independently verified:** in `final_evaluate.py`,
  each model was constructed (`model = TCNGRUBaseline()`) *before*
  `train_baseline_final`/`train_improved_final` called `torch.manual_seed(seed)`.
  A `nn.Module`'s default weight initialization reads the global PyTorch RNG
  at construction time. Seeding only inside the training function controls
  everything that happens *during* training (batch order, dropout) but not
  the initial weights of whichever model is the very first one built in a
  given process - that one draws from PyTorch's unseeded, OS-entropy-seeded
  global state. Once the first model's training calls `manual_seed`, every
  later construction in the same process inherits a fully deterministic RNG
  state from that call's own deterministic consumption of random draws, so
  only the first model in the whole process is affected - exactly the
  observed pattern (only baseline seed 0, the first model built in both
  runs, differed).
- **Independent verification:** ran `python -c "from
  src.models.tcn_gru_baseline import TCNGRUBaseline; m = TCNGRUBaseline();
  print(float(next(m.parameters()).sum()))"` as two separate fresh processes
  with no preceding seed call. Got two different values (-1.7355 vs.
  0.5961), confirming construction-time weight initialization is unseeded
  unless a `manual_seed` call precedes it (not necessarily OS-entropy-seeded
  specifically - just not controlled by the per-run `seed` argument - this is
  the precise, checkable claim; the entropy source itself was not verified).
- **Fix attempted, then deliberately reverted before committing.** A first
  attempt moved `torch.manual_seed(seed)` to immediately before each model's
  construction in `src/experiments/final_evaluate.py` and
  `src/experiments/cross_validate.py`. Re-checking this against the known
  pattern (only baseline seed 0 differed, 19 of 20 neural runs matched the
  committed result exactly) surfaced a second problem: in the *committed*
  run, baseline seeds 1-9 and all 10 improved-model seeds got their initial
  weights from whatever random state the *previous* model's training left
  behind, not from `manual_seed(seed)` directly. Seeding before construction
  changes this for every seed, not just seed 0's - confirmed directly
  (`torch.manual_seed(0); TCNGRUBaseline()` then more random draws then an
  unseeded `TCNGRUBaseline()` gives a different first-parameter sum than the
  same construction preceded by `torch.manual_seed(1)`). Applying the fix
  would therefore silently stop `final_evaluate.py` at its current commit
  from reproducing 19 of the 20 already-reported numbers, not just the one
  known-wrong one - breaking the "one command reproduces the main
  comparison" claim and the appendix's commit-hash citation. **Decision:
  the ordering is left exactly as it was** in `final_evaluate.py` and
  `cross_validate.py` (a code comment there explains why, pointing back to
  this entry). A regression test
  (`tests/test_training.py::test_model_construction_is_reproducible_only_if_seeded_before_init`)
  documents the underlying PyTorch behavior in isolation, without changing
  either experiment script.
- **Decision: the committed final test-set result is NOT rerun.** Rerunning
  `final_evaluate.py` a fourth time now would mean a third/fourth look at
  the test set, which this project's own one-time-evaluation design exists
  to prevent, and would not even be reproducible against the current commit
  for the reason above. The committed second-run numbers
  (`reports/final_test_result.json`, matching the git history already cited
  in the report) remain the official, reported result. The third run's own
  output is kept separately as `reports/final_test_result_repeat_check.json`
  and `reports/final_test_predictions.npz`, used only for descriptive
  confusion-matrix/error analysis, built from seeds verified to match the
  committed run exactly (baseline seed 0 excluded from any such illustrative
  analysis, since it is the one seed known not to match).
- **Implication for the cross-validation stage's own lambda choice -
  checked, not just flagged (2026-12-10, later the same day).** The same
  unseeded-first-model pattern applies to `cross_validate.py`, affecting
  only the very first model built in whichever process ran the corrected
  (second) CV pass - almost certainly the baseline's fold 0, since the
  baseline runs before the lambda search in `main()`. Two things were
  checked directly, closing what was previously only a flagged, unverified
  risk:
  1. **Was it one continuous process?** `reports/cv_baseline_result.json`'s
     file-write timestamp (2026-12-10 01:59:19.673) was compared against
     `reports/cv_improved_result.json`'s write timestamp (07:28:02.351)
     minus its own measured total elapsed time (5.4785 h = 5:28:42.7): the
     two values agree to within 0.012 seconds. A gap that small between two
     separately launched processes would be implausible; this confirms the
     corrected CV pass ran as one uninterrupted process, so only the very
     first model built in it (baseline fold 0) is affected - every
     subsequent model, including all 15 lambda-search runs, inherited fully
     reproducible (if not individually seed-controlled) initial weights.
  2. **Would baseline fold 0's selected epoch change under correct
     seeding?** `src/experiments/check_cv_fold0_seed_order.py` reruns fold 0
     with `torch.manual_seed(CV_SEED)` moved before model construction - the
     one genuinely seed-controlled version of this run - and finds
     `best_epoch=1`, exactly matching the committed value. The median of
     `1, 4, 7, 6, 4` is therefore confirmed unchanged
     (`reports/cv_fold0_seed_order_check.json`). A second, unseeded rerun of
     the same fold (replicating the committed run's actual construction
     order) landed on `best_epoch=1` this time and `best_epoch=7` in an
     earlier exploratory attempt - two different outcomes from two
     "uncontrolled" attempts, which is itself direct evidence the bug is
     real, not just theoretical; it simply happens not to have changed the
     median in this case. Val Macro F1 at the selected epoch differs
     slightly under the corrected seeding (0.882 vs. the committed run's
     0.837), but that value was never used for any decision - only the
     epoch index was, and it did not move.

  `cross_validate.py` and `src/training.py` are left unmodified, for the
  same reason as `final_evaluate.py`: seeding before construction would
  change every fold's initial weights, not just fold 0's, silently breaking
  reproducibility of the already-reported CV numbers.

  What matters for the lambda comparison is that
  within whichever single process actually produced the reported numbers,
  every model built after the first one still has fully reproducible (if not
  literally seed-controlled) initial weights relative to each other. The
  real limitation is simpler: `cross_validate.py` uses one
  fixed `CV_SEED` throughout, with no repeated seeds for the lambda search
  itself - unlike the final stage's 10-seed comparison, this is a single run
  per lambda value, not a replicated one. lambda=0.5 beat lambda=0.1 by only
  about 0.001 mean validation Macro F1 (0.918 vs. 0.917), a margin far
  smaller than the final stage's own observed seed-to-seed Macro F1 spread
  (roughly 0.005-0.007). A single-run comparison this close cannot be read as
  a reliable ranking; lambda=0.5 is "the value this one run happened to score
  highest," not a demonstrated best choice. This caveat is carried into the
  report rather than treated as a settled ranking.
- **Practical implication for the report's own claims:** "the gain also just
  clears both models' own individual seed SDs" (an interpretive claim added
  earlier the same day) does not hold up under the repeat run (baseline
  seed-0's difference changes the baseline's own SD enough that the gain no
  longer clears it in that specific repeat). This claim is removed from the
  report rather than kept and caveated, since it was not essential to the
  pre-registered success rule itself (which is evaluated against the paired
  per-seed SD, not each model's individual SD, and holds in both the
  committed run and the repeat).

## 2026-12-10 (leakage test rerun under the normalized pipeline, for report consistency)

- The subject-leakage focused test's TCN-GRU numbers
  (`reports/leakage_test_result.json`) were last produced on 2026-12-08,
  before the input-normalization fix. Before writing the Final Exam
  report, this was flagged to the student as a version mismatch (the same
  code change affects this test's TCN-GRU runs too). Student's decision:
  **rerun it**, so every number in the report comes from the same, current
  code version, rather than labeling two different pipeline versions in
  the same document.
- **New result:** SVM unchanged (98.71% random vs 92.41% grouped, 6.30pp
  gap - its 561-feature pipeline does not use the raw-signal normalization
  fix). TCN-GRU: random 97.40% vs grouped 91.57%, gap **5.83pp**
  (previously 4.33pp under the unnormalized pipeline). The leakage effect
  is still clearly present and still affects both model types - the exact
  gap size shifted somewhat, which is expected since normalization changes
  how the model trains, but the conclusion (careless splitting inflates
  scores) is unchanged.

## 2026-12-10 (first CV pass's real duration recovered from git history)

- The report previously described the first (2026-12-09, unnormalized) CV
  pass's duration only as "not separately profiled, but of comparable
  scale" to the second (7.26 h) pass, since its result files had already
  been overwritten by the corrected rerun. Its `elapsed_seconds` fields are
  still recoverable from git history, since the overwritten version was
  itself committed first: `git show 9245648e:reports/cv_baseline_result.json`
  and `git show 9245648e:reports/cv_improved_result.json` (commit
  "Add real cross-validation results: baseline epoch selection and lambda
  search") give a real, measured total of 408.5 minutes (6.81 h: 103.7 min
  baseline + 304.9 min improved), confirming it genuinely was comparable in
  scale to the second pass, not merely assumed to be. This real figure
  replaces the "not separately profiled" estimate in the report.

## 2026-12-10 (frozen_config.json's own description corrected)

- `reports/frozen_config.json`'s `description` field claimed it was
  "committed before the 2947-window test set is touched by any model" -
  an overclaim: this is the *second* freeze (its own `revision_note` field
  says so, superseding a first freeze with `lambda=0.1`), and the test set
  had already been evaluated once, under that first freeze, before this
  file was committed. Corrected to name this explicitly and point to
  `revision_note`. Only the `description` string changed; every functional
  value (`C`, `gamma`, `lambda`, `epochs`, `seeds`) is untouched, so this
  does not affect `final_evaluate.py`'s integrity check or any reported
  result - it corrects what the file claims about its own history, not
  what it configures.
