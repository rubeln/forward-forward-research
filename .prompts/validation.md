Task: Retrain the four test-selected methods with validation-based checkpoint selection, and update Tables 4.3 and 4.5 of the thesis accordingly.

## Context

Thesis chapter: /data/sfsf/private_workspace/thesis/latex/tex/chapters/chapter4_2.tex
- Table 4.3 = tab:exp-results (nRMSE of all methods), Table 4.5 = tab:exp-ladder (effect of individual steps), Table 4.6 = tab:exp-cost.
- Table 4.2 = tab:exp-methods, in chapter4_1.tex. Its caption and the protocol section sec:exp-protocol describe the selection rule.

Reviewer feedback: four methods select their checkpoint on the test split, which makes Tables 4.3 and 4.5 unfair. Fix: retrain these four methods with validation-based selection, the same rule ResC+ and RGL already use, so no test data influences any choice.

The four methods (marked with a dagger in Table 4.3):
| Thesis name | Script (in /data/sfsf/private_workspace/forward-forward-research/) | Mode |
|---|---|---|
| Adam-Base | fo_basic/forward_once_regression_multiple.py | adam |
| FO-Base | fo_basic/forward_once_regression_multiple.py | forward_once |
| Adam-ResC | fo_progressive_residual_regression/forward_progr_res_reg.py | adam |
| FO-ResC | fo_progressive_residual_regression/forward_progr_res_reg.py | forward_once |

The bug: in run_experiment, the best epoch is chosen by test MSE (best_fo_test_mse / best_ad_test_mse and their states, roughly lines 483-548 in fo_basic and 542-610 in fo_progressive_residual_regression). Verify this by reading the code before you change it.

Reference (do not modify): adam_local_residual_cascade/train.py and fo_local_residual_cascade/train.py (ResC+). They carve the validation split from the training portion with VAL_FRACTION = 0.125 (10% of the data) and keep the epoch with the lowest validation MSE. The RGL code in ff_residual_goodness_landscape/train.py follows the same convention in the thesis repo.

## Requirements

1. Selection rule. Split off validation from the training portion exactly as ResC+ does (same seeded permutation, same VAL_FRACTION), and fit on the rest. After each epoch compute validation MSE and keep the weights of the epoch with the lowest validation MSE (ties: earliest epoch). Test metrics may be logged per epoch for monitoring, but must never feed a decision. Do not add early stopping.
2. Keep everything else unchanged: architecture, MAX_EP, learning rate, batch size, optimizer, initialization, seeds, test split, metric definitions, and the saved-model format, so predict.py still works. Do not modify FF-Base, FF-ResDA, RGL, RGL+, or ResC+ code or results.
3. Side result. For each of the four methods, also record the metrics of the last epoch (no selection) in a separate CSV, for example results_last_epoch/. Do not put these numbers in Table 4.3; they are for the user to decide between the two options.
4. Back up first. Before running anything that writes results, copy the current results and trained_models/ and performance/ directories of both projects to a folder outside the repos (for example /tmp/ff_backup_<date>).
5. Reproduce before you change. Using the current code, reproduce at least one unchanged Table 4.3 value (for example, ResC+ for Adam or FO on one dataset) and one value of the four methods. This establishes:
   - Seed setting. fo_basic uses N_SEEDS = 5 and predict.py reports the mean over seeds, but the Table 4.3 caption says "one training run per target". Determine which setting the thesis numbers use and use the same one. If you cannot match them, stop and report.
   - Metric. Table 4.3 is normalized RMSE on the standardized target, and Rel. MSE is the geometric mean over targets of the MSE divided by the FF-Base MSE. Derive nRMSE exactly as the existing numbers were derived (check predict.py, which uses the training-target std for scaling).
6. Run all 14 targets of Table 4.3 for the four methods. Training is long, so run it in the background and poll the log. The projects can be run with run_all.py --projects fo_basic,fo_progressive_residual_regression (mind --seeds), or with the scripts directly.

## Thesis updates

- Table 4.3: replace the four rows (Adam Base, Adam ResC, FO Base, FO ResC) with the new values. Remove the dagger from these rows and from the caption. Recompute bold (best per row), Mean, and Rel. MSE. Confirm the other rows are unchanged.
- Table 4.5 (tab:exp-ladder): recompute every row that involves these methods (geometric mean, median, number of improved targets). Remove the dagger and double dagger markers that no longer apply, and update the caption.
- Table 4.2 (tab:exp-methods): update the dagger note in the caption if it no longer applies.
- Protocol (sec:exp-protocol, chapter4_1.tex, or wherever it sits): state that the four methods now use the same validation split as ResC+ and RGL, so the fit set is 70% of the data. Also check whether the seed setting differs from what the text says.
- Text in chapter4_2.tex: find and rewrite every sentence that depends on the old numbers or on test-split selection. Search for "test split", "dagger", "Adam-Base", "FO-Base", "Adam-ResC", "FO-ResC", "best on", "lowest mean", "Rel.", and "Four methods select". Pay particular attention to these paragraphs: "Comparison with other schemes", the Adam-family paragraph after Table 4.5, "Three explanations", and "Discussion and Limitations". Recompute all counts ("best on $k$ targets", "better on $k$ of 14") from the new tables. Remove the sentence stating that four methods select on the test split, or replace it with a statement about the new protocol.
- If a conclusion changes qualitatively (for example, Adam-Base is no longer the strongest method), state the change explicitly in your report. Do not smooth it over.
- Table 4.6 and any figures in latex/tex/img/ that depend on these four models (layer error, spectrum, comparison plots): check whether they change. Regenerate them with the existing scripts where that is straightforward and update the text; otherwise list them in your report.
- Write in the formal scientific style of the surrounding text. Do not edit the PDF. Only add code comments where the logic needs clarification.

## Validation

- Show a diff of the selection code and confirm that no test metric is read in any selection step.
- Smoke-test one method on one dataset with a small epoch count, then run the full set.
- Check that the reloaded checkpoint reproduces the reported test metric of the selected epoch.
- Compile the thesis (use the Makefile in latex/tex, or latexmk). Fix any LaTeX error you introduced. Run latex/tex/scripts/lint.sh if it exists.
- Do not commit. Delete scratch files you created in the repos. Keep the backup in /tmp and report its path.

## Report back

- Old and new nRMSE for the four methods in Table 4.3, with the per-target changes.
- Which conclusions in the text changed.
- Side results from the last-epoch runs.
- Any discrepancy you found (seed setting, metric definition, reproduction mismatches).
- The list of changed files in both repos.