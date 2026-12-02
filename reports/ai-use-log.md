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

- **Task:** Find and verify published solutions using the exact UCI HAR dataset.
  **AI did:** Searched the literature, fetched and read four candidate papers in
  full (Anguita et al. 2013, Raja Sekaran et al. 2024, Yin et al. 2026, Khan and
  Ahmad 2021).
  **Student did:** Reviewed each candidate, asked follow-up questions when a
  paper's relevance or access was unclear, obtained full-text access to the
  initially paywalled Khan and Ahmad (2021) paper through the university library,
  and made the final decisions on which papers to keep, exclude, or build on.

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

## Notes

- This log will be extended during implementation with accepted/rejected code
  suggestions and executed-test evidence, per the Final Examination's AI-use
  record requirement (at least two genuine AI-generated errors or unsupported
  claims, independently checked).
- Entries describe what actually happened; nothing here is invented to satisfy
  the requirement.
