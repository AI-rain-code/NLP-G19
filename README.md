# CSC5515 • Group 19 • TRAM-BN

## Kaggle CPU reproduction (recommended for grading)

Extract the outer submission ZIP. Upload CSC5515_G19_Code.zip as a private Kaggle Dataset, then import Kaggle_Reproduce_Report.ipynb (also provided separately in the outer archive) into a new Kaggle Notebook. Attach the dataset using Add Input, use CPU, and leave Internet off. Run the cells in order. The launcher checks the actual package SHA-256 manifest, runs the offline scoring script and regression tests, optionally regenerates supplementary tables and plots, and produces a ZIP under /kaggle/working. If more than one code package is mounted, set CODE_INPUT explicitly. No model calls, raw review inputs or model weights are needed to recreate the main table; the launcher executes only the offline scripts. The launcher source was syntax-checked; the same underlying scripts were executed in a clean local copy, not on Kaggle itself.

## Reproduce the main results table offline

Extract this archive to a writable directory. Open a terminal there and run

    python reproduce.py

Python 3.10+ is sufficient. On Windows, py -3 reproduce.py also works. No package installation, credential, network, GPU or Kaggle account is needed for this command. It overwrites results/main.csv and results/main_rows.tex. Copy main_rows.tex to the root of the LaTeX project to refresh the main results table. Run the regression suite with

    python -m unittest discover -s tests -v

The inputs are 1,500 shuffled, de-identified rows from NB10 05_SCORED_PREDICTIONS.csv. Each row retains one gold label and the 21 outputs used by the nine comparisons. The same row always denotes the same message across methods. The export omits source text, original IDs and review notes. Its order is unrelated to the original order, so do not join it by row number to another file.

The script constructs each four-by-five confusion matrix, checks all cells against NB10_04_TEST_CONFUSION.csv, computes the unweighted mean of four class F1 values and calculates accuracy. The fifth prediction column retains invalid answers. Three-run rows summarize scores by arithmetic mean and sample standard deviation. A missing deviation denotes a single run. The script checks NB10_06_SEED_MEAN_SD.csv to absolute tolerance 1e-12. It exits with an error on disagreement. The tests also independently check the paired harm/recovery figure and the review counts.

## Reproduce the additional results and figures
For annotation counts, agreement, split and nested cohort counts, class-wise results, hypothesis tables, threshold detection counts, fixed-model bootstrap intervals, ablations, primary and matched-secondary costs, secondary representation comparison, target/demo comparisons and the three numerical figures:

    python -m pip install -r requirements-figures.txt
    python extended_results.py

This verifies the 600 categorical annotations against the archived reference agreement values and validates the pooled confusion and reviewed-error counts. It writes supplementary *_rows.tex and vector PDFs to results/. The primary paired bootstrap intervals, cost and factorial results are read from preserved archived outputs. Fixed-configuration bootstrap intervals are calculated from the existing 1,500 group-distinct prediction rows in additional_tables.py; this command performs no new inference. It recomputes only the supplementary fixed-configuration bootstrap draws. Copy the resulting .tex and PDF files into the LaTeX directory to update the presentation. The normalization examples and the two workflow diagrams have editable sources in the LaTeX archive. The course-only annotated pair archive is a separate deliverable, with 600 final paired records plus 30 pilot records and 60 diagnostic error cases (the latter may overlap the test sample).

## Trace each analysis

- config/ contains the frozen prompts, ordered demo IDs, Qwen runtime, fitted routing parameters and feature code. NB03 holds the rule dictionary. Appendix B describes the turn order.
- evidence/ contains original aggregate records and de-identified exports. NB10 files 07 and 08 support RQ1 and RQ3. Files 09, 12 and 13 support RQ2. File 15 contains inference costs. NB11 files 04, 06, 08 and 14 cover the matched random simulation, error trade-off, ablations and costs. NB11_review_categories.csv preserves the 60 case codes. NB14 is development-only. NB20 records parser parity for the historical audit.
- Tests use actual RAIS outcomes. Cached routing is a secondary diagnostic. It disagreed with the actual request on three of 4,500 decisions.
- docs/annotation_guidelines.txt contains the review instructions. The independent reviewers and the adjudicator supplied the decisions. Never generate missing annotations from predictions.

## Full experiments on Kaggle

The notebooks are source copies with saved outputs and execution metadata cleared. Running the models is optional for reproducing the paper table. For a historical replay, mount the corresponding original versions of the upstream files listed in docs/mounts.txt in a fresh Kaggle notebook, import the stage and run its cells in order. Verify the paths in its first configuration cell. Save the output and its manifest together. Resume inputs only apply to matching partial runs. Access to the original private reviews, grouped IDs, and model checkpoints is needed. Some Kaggle datasets are private. Request access from the group for authorized replication. Source papers and access information appear in references 1 and 2 of the report. Respect the terms of the source distributions.

1. Run NB01 for deduplication and the group split, NB02 for the transliteration resource audit and NB03 for the rule-based views. NB04 prepares review material. Complete independent human review and quality control outside the training pipeline. Use the original validated review packages for exact replay.
2. NB05 runs the Qwen pilot and development inference. NB06 trains the selector on 1,999 eligible examples. NB07 trains the sparse classifiers. NB08 fine-tunes XLM-R. Keep development and held-out data separate.
3. NB09 generates test predictions before the label join. NB10 joins the sealed test and human labels and computes the statistics. NB11 uses those saved outcomes for diagnostic comparisons and review sampling. Manual categorization is a separate step.
4. NB12A → NB12B → NB13 → NB14 are subsequent review, design, pilot and development comparison. They are not needed to reproduce the locked core table.
5. NB15 → NB15B → NB15C → NB15D → NB16A → NB17 are the exploratory contextual, factorized, calibration, consolidation and diagnostic stages. NB15B is diagnostics on the earlier frozen scores; later screens are historical, not acceptance to a new test. Do not retune the exposed development holdout.
6. NB18A-V3 → NB18B → NB18C → NB19 → NB20 → NB21 → NB21B contain archival parity, preparation, and human-review work; selected historical variants are included for tracing the progress section. These stages may depend on earlier NB18A snapshots and additional recovery packages not bundled here. Their successful execution does not authorize collection, official database modifications, or independent scoring. Use the archived version-specific inputs and require actual human signoff. Do not run the audit stages simply to regenerate report metrics.

See docs/EVIDENCE_MAP.md for exact result-to-source correspondence; docs/later_notebook_sources.csv records the later source notebook names and original hashes.

The Qwen and XLM-R GPU runs used separate environments. Use requirements.txt for the recorded Qwen stack and requirements-xlmr.txt for NB08 in a separate environment. These are Linux CUDA environment specifications. The archived evaluation used Python 3.13.16. Supporting notebook utilities depend on the Kaggle image. Use one NVIDIA T4 with Internet enabled for model downloads. Follow each notebook's device checks. If authentication is necessary, supply HF_TOKEN through the environment or Kaggle Secrets.

The packaged notebook copies pin NB05 to cdbee75f17c01a7cc42f958dc650907174af0554 for Qwen/Qwen3-4B-Instruct-2507 and NB08 to e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 for FacebookAI/xlm-roberta-base. NB15 pins the three archived encoder revisions in config/ENCODER_REVISIONS.json including the same XLM-R revision, E5-small and BGE-M3. Versioned downstream stages retain upstream hash and revision checks. Confirm the recorded environment and upstream files before proceeding. The demonstration and fine-tuning settings are 42, 123 and 2026. NB10 uses bootstrap seed 20261127. NB11 uses 20261128.

Archived stages deliberately verify hashes. Downloading a newer copy, rerunning training or changing a library can change a file hash. On mismatch, restore the original version for exact replay. For an independent rerun, keep a separate run directory, verify each new upstream manifest and record the new anchors before continuing. Do not disable validation or mix new and archived runs. GPU results can vary. This code archive excludes weights, the full source corpus, individual reviewer worksheets and the historical review database. Full GPU replay has not been rerun with these newly pinned source copies; archive hashes and the offline scorer were verified. The separately supplied annotation archive contains paired text for authorized coursework use only. The 600-row categorical export retains pseudonymous sample IDs for integrity checks, without source text. It is not claimed to be fully anonymous.
