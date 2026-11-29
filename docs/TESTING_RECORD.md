# Testing record

Generated from the actual pytest run (`docs/pytest_junit.xml`, 2026-11-29T12:39:18.041806+00:00).

**Result: 45 of 45 test cases passed**, 0 failed, 0 skipped.

Command: `xvfb-run -a -s "-screen 0 1400x1000x24" python -m pytest -v --junitxml=docs/pytest_junit.xml`  (GUI tests need a display; on a desktop just run `python -m pytest -v`).

| ID | Area | Test case | Expected result | Actual result | Time (s) | Status |
|---|---|---|---|---|---|---|
| TC-01 | Dataset loading | `test_raw_dataset_loads_with_expected_shape` | Raw CSV loads with 169,716 rows x 16 columns | As expected | 0.14 | PASS |
| TC-02 | Dataset loading | `test_raw_dataset_unchanged` | Raw CSV SHA-256 equals the recorded checksum (original data unchanged) | As expected | 0.03 | PASS |
| TC-03 | Data validation | `test_train_and_test_csv_exist_and_validate` | Train.csv/test.csv pass structure validation, no missing targets | As expected | 0.07 | PASS |
| TC-04 | Data validation | `test_validation_rejects_missing_column` | Missing column raises DataValidationError | As expected | 0.00 | PASS |
| TC-05 | Data validation | `test_validation_rejects_unknown_category` | Unknown category level raises DataValidationError | As expected | 0.00 | PASS |
| TC-06 | Data validation | `test_validation_rejects_unknown_label` | Unknown target label raises DataValidationError | As expected | 0.00 | PASS |
| TC-07 | Preprocessing | `test_cleaning_removes_unlabelled_and_no_oct_rows` | Cleaning keeps 115,332 labelled rows with OCT data, no duplicates | As expected | 0.22 | PASS |
| TC-08 | Patient-level split | `test_no_patient_overlap_between_train_and_test` | No patient ID appears in both Train.csv and test.csv | As expected | 0.01 | PASS |
| TC-09 | Patient-level split | `test_split_is_reproducible_and_stratified` | Same seed -> same split; ~20 % test rows; class shares within 2 pp | As expected | 1.23 | PASS |
| TC-10 | Patient-level split | `test_saved_split_matches_regenerated_split` | Saved test.csv patients equal a freshly regenerated split | As expected | 0.68 | PASS |
| TC-11 | Patient-level split | `test_verify_split_detects_overlap` | verify_split raises when patients overlap | As expected | 0.01 | PASS |
| TC-12 | Preprocessing | `test_preprocessor_output_is_finite_and_fit_on_train_only` | Pipeline fitted on train transforms test to 22 finite features | As expected | 0.10 | PASS |
| TC-13 | Preprocessing | `test_preprocessor_handles_missing_and_invalid_values` | Negative voxels, missing category, out-of-range days are imputed | As expected | 0.08 | PASS |
| TC-14 | Preprocessing | `test_target_encoding_roundtrip` | Label encode/decode round-trip is lossless | As expected | 0.00 | PASS |
| TC-15 | GUI input validation | `test_valid_form_parses` | A valid form parses into a complete record | As expected | 0.00 | PASS |
| TC-16 | GUI input validation | `test_invalid_inputs_are_reported[DaysSinceBaseline--required]` | Invalid input rejected: DaysSinceBaseline--required | As expected | 0.00 | PASS |
| TC-17 | GUI input validation | `test_invalid_inputs_are_reported[DaysSinceBaseline-abc-whole number]` | Invalid input rejected: DaysSinceBaseline-abc-whole number | As expected | 0.00 | PASS |
| TC-18 | GUI input validation | `test_invalid_inputs_are_reported[DaysSinceBaseline-12.5-whole number]` | Invalid input rejected: DaysSinceBaseline-12.5-whole number | As expected | 0.00 | PASS |
| TC-19 | GUI input validation | `test_invalid_inputs_are_reported[DaysSinceBaseline-99999-between]` | Invalid input rejected: DaysSinceBaseline-99999-between | As expected | 0.00 | PASS |
| TC-20 | GUI input validation | `test_invalid_inputs_are_reported[IRF--required]` | Invalid input rejected: IRF--required | As expected | 0.00 | PASS |
| TC-21 | GUI input validation | `test_invalid_inputs_are_reported[IRF--1-negative]` | Invalid input rejected: IRF--1-negative | As expected | 0.00 | PASS |
| TC-22 | GUI input validation | `test_invalid_inputs_are_reported[SRF-ten-number]` | Invalid input rejected: SRF-ten-number | As expected | 0.00 | PASS |
| TC-23 | GUI input validation | `test_invalid_inputs_are_reported[SHRM-nan-finite]` | Invalid input rejected: SHRM-nan-finite | As expected | 0.00 | PASS |
| TC-24 | GUI input validation | `test_invalid_inputs_are_reported[RPE-57999361-exceeds]` | Invalid input rejected: RPE-57999361-exceeds | As expected | 0.00 | PASS |
| TC-25 | GUI input validation | `test_invalid_inputs_are_reported[Eye--select]` | Invalid input rejected: Eye--select | As expected | 0.00 | PASS |
| TC-26 | GUI input validation | `test_invalid_inputs_are_reported[Gender-Other-must be one of]` | Invalid input rejected: Gender-Other-must be one of | As expected | 0.00 | PASS |
| TC-27 | GUI input validation | `test_all_errors_reported_together` | Several invalid fields are reported together | As expected | 0.00 | PASS |
| TC-28 | GUI input validation | `test_thousands_separators_accepted` | '6,234,296' is accepted as 6234296 | As expected | 0.00 | PASS |
| TC-29 | GUI functionality | `test_gui_launches_and_predicts` | GUI launches, predicts a valid class equal to the direct model call | As expected | 0.45 | PASS |
| TC-30 | GUI functionality | `test_gui_shows_validation_errors` | Invalid field shows inline error, no prediction made | As expected | 0.11 | PASS |
| TC-31 | GUI functionality | `test_gui_example_and_clear` | Load example fills the form; Clear resets all fields | As expected | 0.24 | PASS |
| TC-32 | GUI functionality / error handling | `test_gui_handles_missing_model` | GUI starts without a model, shows status message, Predict is blocked | As expected | 0.04 | PASS |
| TC-33 | Model training | `test_all_candidate_models_train_and_predict` | All 8 candidate pipelines fit and predict valid classes | As expected | 9.28 | PASS |
| TC-34 | Model training | `test_grouped_cv_runs` | StratifiedGroupKFold CV runs and gives macro-F1 > 0.2 | As expected | 0.52 | PASS |
| TC-35 | Model saving/loading | `test_model_save_and_load_roundtrip` | joblib save/load gives identical predictions | As expected | 0.23 | PASS |
| TC-36 | Model saving/loading | `test_checkpoint_loads_and_metadata_consistent` | best_model.joblib loads; metadata feature/class order match config | As expected | 0.08 | PASS |
| TC-37 | Prediction consistency | `test_predictions_are_deterministic_and_valid` | Repeated predictions identical; probabilities sum to 1; argmax = label | As expected | 0.20 | PASS |
| TC-38 | Prediction consistency | `test_single_record_prediction_matches_batch` | Single-record (GUI path) prediction equals batch prediction | As expected | 0.11 | PASS |
| TC-39 | Error handling | `test_prediction_requires_all_features` | Missing input feature raises a clear ValueError | As expected | 0.06 | PASS |
| TC-40 | Error handling | `test_missing_checkpoint_gives_clear_error` | Missing checkpoint raises FileNotFoundError with instructions | As expected | 0.00 | PASS |
| TC-41 | Testing workflow | `test_testing_workflow_produces_outputs` | src.test writes report, confusion matrix, metrics, predictions; model file not modified | As expected | 2.38 | PASS |
| TC-42 | Web app (Streamlit) | `test_web_app_starts_without_errors` | Streamlit app runs headlessly without exceptions | As expected | 0.32 | PASS |
| TC-43 | Web app (Streamlit) | `test_web_app_predicts_same_as_model` | Web prediction equals the direct model call; history updated | As expected | 0.52 | PASS |
| TC-44 | Web app (Streamlit) | `test_web_app_shows_validation_errors` | Invalid input shows an inline error, no prediction | As expected | 0.19 | PASS |
| TC-45 | Web app (Streamlit) | `test_web_app_example_and_clear` | Load example sets true label; Clear empties the form | As expected | 0.25 | PASS |

## Additional manual / scripted checks

| Check | Expected | Actual | Status |
|---|---|---|---|
| `python -m src.train` end-to-end | Completes, saves checkpoint, figures and results | Completed (see `results/train_log.txt`) | PASS |
| `python -m src.test` end-to-end | Loads checkpoint and test.csv, writes reports, no retraining | Completed (see `results/test/`) | PASS |
| `python gui/app.py` under Xvfb (`gui/screenshot_demo.py`) | Window renders, prediction and validation errors shown | Screenshots in `docs/` | PASS |
| `streamlit run web/app.py` in headless Chrome | Page loads, example predicted, validation error shown | Screenshots `docs/web_screenshot_*.png` | PASS |
| Notebooks executed with nbconvert | All cells run without error | Executed outputs saved in `notebooks/` | PASS |
