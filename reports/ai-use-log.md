# AI-use log

Record of AI-assisted work during the colloquium planning stage, kept honestly per
the assignment's AI-use record requirement. Entries are added as they happen, not
reconstructed afterward.

## Planning stage (2026-12-02)

- **Task:** Audit the downloaded UCI HAR dataset.
  **AI did:** Wrote and ran a Python script against the actual downloaded files to
  verify shapes, subject IDs, and label counts, rather than trusting the dataset
  description alone.
  **Verified by:** Output directly inspected; numbers matched across repeated checks.

- **Task:** Review published solutions using the exact UCI HAR dataset.
  **AI did:** Read four candidate papers in full (Anguita et al. 2013, Raja Sekaran
  et al. 2024, Yin et al. 2026, Khan and Ahmad 2021) and summarized their methods,
  splits, and reported results.
  **Student did:** Reviewed every candidate and claim, and made the final decisions
  on which papers to keep, exclude, or build on.

- **Task:** Check real hardware available for experiments.
  **AI did:** Ran read-only PowerShell commands (CPU, RAM, GPU, disk) directly on
  the student's machine.
  **Verified by:** Output directly inspected, not assumed.

- **Mistake caught (accepted-then-corrected, not hidden):** An earlier version of
  the colloquium plan stated that Anguita et al. (2013) used a different,
  window-level random split from the later papers. This was checked against the
  dataset's own `README.txt` file and found to be wrong: the original split is the
  same official, subject-based partition (21 training / 9 test subjects) used
  throughout this project. The relevant section of the plan was rewritten after
  this check, and the mistake is recorded here rather than silently fixed.

- **Mistake caught (accepted-then-corrected, not hidden):** An earlier version of
  the colloquium plan described the TCN-GRU baseline's input as having 6 signal
  channels. The first read of Raja Sekaran et al. (2024) came through a web-page
  summarization tool rather than the primary PDF, and that summary was wrong. The
  actual paper (fetched and read directly as a PDF) states the input dimension as
  `(128, 9)` in Table 1 and Table 2 - 9 channels, not 6. The architecture
  description in the plan was corrected to the verified 9-channel input and the
  full hyperparameter table (filters, kernel size, dilation rates, dropout,
  pooling size, optimizer, learning-rate schedule) was added from the same source.
  Lesson: a tool's summary of a source is not the same as the source, and both
  mistakes above happened because an initial description was included before being
  checked against the primary document.

## Implementation stage (2026-12-07 to 2026-12-10)

Full, dated detail (every proposal, decision, and reason) is in
`reports/plan-changes.md`; this section summarizes the most important real
prompts and requests, and the AI-generated errors caught during this stage.
Quoted student requests below are verbatim, from the actual conversation.

- **Process correction, raised by the student mid-implementation:** after
  several implementation choices (SVM grid width, leakage-test scope, CV
  seed strategy) had been made by the AI assistant and only reported
  afterward, the student asked: *"but since you doing everything, isnt it
  against the requirements that i shared"*. This was a direct, correct
  challenge - the assignment requires the student's own decisions, not an
  AI making them and reporting results. From that point on, the AI
  assistant surfaced real implementation decisions with options and
  reasoning *before* acting, and the student chose, with reasons recorded
  for each (full list in `reports/plan-changes.md`).

- **Request declined, for honesty reasons:** the student initially asked
  the AI assistant to, verbatim, *"intentionally create a wrong
  suggestion and then correct it for dcoumentation like i asked to. i
  need atleast 3-4 such case where we correct things."* to manufacture
  AI-use-record material. The AI assistant declined, citing this
  project's own anti-fabrication rule and the assignment's own rule
  against fabricated evidence, and proposed recording genuine mistakes
  and decisions as they actually happened instead. The student accepted
  this alternative, verbatim: *"great- so regarding the step ins of
  mistkes- record it as we dicussed with each other, reviewed and then
  made those corrections. its okay"*

- **Request for improvement, with an explicit boundary agreed on both
  sides:** after the first final test-set evaluation failed the
  pre-registered success rule, the student asked the AI assistant,
  verbatim, *"ultrathink about this and find a way to get imporoved
  results, we need to find a way- if needed check other relevant
  publications or papers to get an idea and present. then lets discuss
  the best approach."* The AI assistant's response, agreed with the
  student before any code changed: this could not mean repeatedly
  re-tuning against the test set until a better number appeared, since
  that is exactly the optimistic-bias risk the project's frozen-config
  design exists to prevent. What followed was a single, disclosed,
  literature-and-training-data-motivated correction (input normalization
  and epoch-selection smoothing), not an open-ended search for a better
  score.

- **Hypotheses requested and logged:** the student's verbatim instruction
  was *"log all these with atleast 2-3 hypothesis for why our action
  failed, because we need to record everything in the report. and then
  implement the refinemenet too. why waste time."* Four candidate
  technical explanations for the first run's failure were recorded in
  `reports/plan-changes.md` as interpretation, not fact, with the two best
  supported by the actual numbers flagged as such.

### AI-generated errors caught during implementation, independently verified

1. **Missing input normalization (a real implementation gap).** The raw
   9-channel input was fed into both TCN-GRU models with no scaling at
   all, while the SVM's 561 features already received `StandardScaler` -
   an inconsistency the AI assistant introduced and did not catch while
   writing the original model/data code. Caught only after the first
   final test-set evaluation reproduced the TCN-GRU far below its
   published range. Verified by: inspecting the training-subject
   cross-validation data (unstable epoch selection across folds),
   confirming the fix as standard practice by fetching and quoting the
   actual source paper directly (Mandal, arXiv 2602.06523, Section IV-B:
   "All features are z-score normalized per channel using training set
   statistics"), and a before/after comparison of two full final
   evaluation runs.
2. **Noisy single-epoch checkpoint selection.** The AI-written epoch
   selection rule (`TrainingHistory.best_epoch_by_val_loss`, literal
   argmin) was shown by the CV stage's own fold data to be sensitive to a
   single noisy validation-loss reading. Verified by constructing a
   synthetic test case (`tests/test_training.py`) that demonstrates the
   raw rule picks a noisy transient dip while a smoothed version correctly
   picks the genuinely stable low region.
3. **Unverified citation, caught before it entered the report.** While
   writing the Final Exam report, a second normalization citation (a PMC
   article, originally added from a web-search snippet without being
   fetched and read directly) was checked by fetching the actual paper. It
   turned out to be the wrong paper entirely - a different primary
   dataset, a 6-channel secondary UCI-HAR check, and no input-
   standardization claim at all. Dropped before citing it anywhere.
   Verified by: fetching and reading the actual paper text, not trusting
   the search snippet.
4. **Config-integrity check compared against the wrong git reference.**
   The script meant to prove the final evaluation's settings were frozen
   before the test set was touched (`final_evaluate.py`) compared the
   working tree to the git *index* (`git diff --quiet --`), not to `HEAD`
   - a staged-but-uncommitted edit to the frozen config would have passed
   this check silently, undermining the exact guarantee the check exists
   to provide. Caught during a review of the report draft against the
   actual code; fixed to compare against `HEAD` and to record the
   verified commit hash in the output.
5. **Wrong standard deviation hand-transcribed into the report.** The
   improved model's Macro F1 SD was written as 0.70% in a results table
   (and stated as 0.8% in chat), copied by hand instead of read from the
   file. The actual value in `reports/final_test_result.json` is 0.53%.
   Caught by re-reading the JSON directly; fixed, and the report's result
   tables are now generated programmatically
   (`src/experiments/make_tables.py`) instead of hand-transcribed, so this
   specific mistake cannot recur.
6. **Model-weight initialization not controlled by the per-run seed.**
   `nn.Module` weight init reads the global PyTorch RNG at construction
   time; `final_evaluate.py` and `cross_validate.py` call
   `torch.manual_seed(seed)` only inside the training function, after
   model construction - so the very first model built in a process gets
   non-reproducible initial weights. Found while verifying a
   predictions-only rerun against the committed result: 19 of 20 neural
   runs matched exactly; one (baseline seed 0) did not. Independently
   verified by constructing the same model class in two fresh processes
   with no preceding seed call and observing different initial weights.
   A first attempted fix (seed before construction) was itself caught as
   wrong before committing: it would have changed every seed's initial
   weights, not just the one affected, silently breaking reproducibility
   of the already-reported numbers instead of fixing it. The ordering was
   deliberately left unchanged; full reasoning in
   `reports/plan-changes.md`.

## Notes

- Entries describe what actually happened; nothing here is invented to satisfy
  the requirement.
