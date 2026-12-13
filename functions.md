# HelmetGuardAI function reference

The app's normal entry point is `python -m streamlit run app.py`. The training and evaluation tools run as separate commands. Links point to the definitions in this folder.

## Application flow

Streamlit creates the runtime directories, initializes SQLite, and loads the cached checkpoint. Uploaded files or webcam snapshots are decoded, normalized, classified, and assigned a decision. The Analyze button saves the original bytes and a database record. History controls and CSV export live at module level, as do the dashboard tabs and browser speech component. Importing `app.py` executes its top-level setup and UI code.

| Function | Inputs, result, and side effects |
| --- | --- |
| [`connect_db()`](app.py#L108) | Yields a SQLite connection with row objects. Commits on success, rolls back on exception, and closes the connection. |
| [`init_db()`](app.py#L122) | Enables WAL, creates the predictions table, and adds the no-helmet probability column to older databases when needed. |
| [`save_uploaded_copy(file_bytes, original_name, digest)`](app.py#L153) | Writes the original bytes under a sanitized timestamped name with a random suffix and returns a project-relative path. The digest argument is unused. |
| [`insert_prediction(record)`](app.py#L167) | Inserts the metadata and result into SQLite. The supplied record includes the path, digest, probabilities, label, and runtime details. |
| [`read_history(limit=500)`](app.py#L190) | Returns a pandas DataFrame of recent rows ordered newest first. It translates the verification flag into display text. |
| [`labeled_metrics(source=None)`](app.py#L212) | Returns the shared metric dictionary for verified rows. Accepts an exact source label or the `__REAL_WORLD__` selector for internet and webcam records. |
| [`clear_history_and_saved_copies()`](app.py#L234) | Deletes prediction rows, then attempts to unlink referenced files under the uploads directory. Returns the number of successful file deletions. |
| [`load_model()`](app.py#L263) | Returns a cached `(model, error)` pair after trying to load the local YOLO classification checkpoint. |
| [`current_device()`](app.py#L273) | Returns `cuda:0` when PyTorch reports CUDA available and `cpu` otherwise. |
| [`class_name_for(model, index)`](app.py#L277) | Resolves a checkpoint class index and returns its canonical label. |
| [`model_supports_no_helmet(model)`](app.py#L284) | Checks whether the model declares a class that maps to `NO_HELMET`. |
| [`run_inference(model, image)`](app.py#L288) | Applies EXIF orientation, converts to RGB, preprocesses, and predicts at 224 px. Returns decision, stored label, top class, confidence, margin, class probabilities, elapsed time, device, and no-helmet support. Raises if classification probabilities are absent. |
| [`metric_card(value, label)`](app.py#L326) | Renders the supplied metric text as a styled Streamlit HTML block. |

## Shared decision and metric logic

| Function | Inputs and result |
| --- | --- |
| [`canonical_class(raw_name)`](helmet_logic.py#L73) | Normalizes names and maps aliases to canonical labels. Unrecognized names return in normalized form. |
| [`supports_no_helmet(canonical_names)`](helmet_logic.py#L79) | Tests membership of the canonical no-helmet label. |
| [`probabilities_by_class(prob_vector, raw_names)`](helmet_logic.py#L83) | Converts fractional probabilities to percentages keyed by canonical label. Raises for unequal input lengths. Alias collisions overwrite earlier values. |
| [`decide(probabilities, threshold=60.0)`](helmet_logic.py#L90) | Returns decision, top class, confidence, and runner-up margin. Scores below the threshold return `UNABLE_TO_DETERMINE`. Empty input raises `ValueError`. |
| [`pad_to_square(image, fill=(114, 114, 114))`](helmet_logic.py#L113) | Centers a non-square image in a square RGB canvas. Returns an already square image unchanged. |
| [`preprocess(image, mode=PREPROCESS_MODE)`](helmet_logic.py#L124) | Applies square padding in `pad_square` mode. The default passes the image through for Ultralytics preprocessing. |
| [`metric_classes(rows)`](helmet_logic.py#L130) | Returns supported labels that occur as verified ground truth in the supplied rows. |
| [`compute_metrics(rows)`](helmet_logic.py#L136) | Computes accuracy, macro precision/recall/F1, per-class support, and confusion-matrix labels and counts. Abstentions count as errors. Empty input returns unavailable metric values. |

## Dataset preparation

| Function | Inputs, result, and side effects |
| --- | --- |
| [`list_images(folder)`](training/prepare_dataset.py#L41) | Lists candidate image files by extension. |
| [`sha256_of(path)`](training/prepare_dataset.py#L45) | Returns a file's SHA-256 digest as hexadecimal text. |
| [`average_hash(path, size=8)`](training/prepare_dataset.py#L49) | Converts an image to a small grayscale hash for similarity checks. Returns `None` on decoding failure. |
| [`hamming(a, b)`](training/prepare_dataset.py#L64) | Counts differing bits in two integer hashes. |
| [`source_key(path)`](training/prepare_dataset.py#L68) | Uses the filename stem before the first double underscore as the source group, or the full stem when the separator is absent. |
| [`cmd_split(args)`](training/prepare_dataset.py#L73) | Deduplicates by exact digest, groups within each class, copies files into split directories, and prints counts. Returns a CLI exit code. |
| [`cmd_audit(args)`](training/prepare_dataset.py#L122) | Reports split support, imbalance, exact duplicate leakage, conflicting labels, and near-duplicates between training and the other splits. Returns a CLI exit code. |
| [`main()`](training/prepare_dataset.py#L177) | Parses the `split` and `audit` subcommands and returns the selected handler's exit code. |

## Training and evaluation

| Function | Inputs, result, and side effects |
| --- | --- |
| [`check_dataset(data)`](training/train_3class.py#L26) | Checks the expected nonempty class folders in train and validation. Exits early when the layout is invalid. |
| [`main()`](training/train_3class.py#L41) | Parses training options, trains the three-class model, validates it, and prints the selected checkpoint path. Ultralytics writes training artifacts. |
| [`main()`](training/evaluate_model.py#L42) | Loads a checkpoint and labeled folders, runs shared preprocessing and decisions, and writes metrics JSON, prediction and error CSVs, and an optional matrix PNG. |

## Tests

The [test module](tests/test_helmet_logic.py) defines four test classes: class-name mapping, decision boundaries, preprocessing, and metric behavior. Run all 16 test methods with `python -m unittest discover -s tests -v`.

