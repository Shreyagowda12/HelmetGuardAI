"""Helmet Wearing Detection — YOLO11m classification (Streamlit).

Uses the user's existing model/best.pt. Prediction history is stored locally in
./data/helmet_predictions.db; uploaded image copies are stored in ./data/uploads/.
"""
from __future__ import annotations

from html import escape

import hashlib
import inspect
import json
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image, ImageOps
import helmet_logic as hl
from dashboard_ui import dashboard_footer, dashboard_header, dashboard_stylesheet, section_title, svg_icon
from image_screening import ImageInputError, decode_image, screen_image
from head_status import HeadStatus
from helmet_type import BicycleHelmetScreen
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Paths and fixed metrics from the user's existing held-out evaluation
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "model" / "best.pt"
PERSON_MODEL_PATH = ROOT_DIR / "model" / "person.pt"
DATA_DIR = ROOT_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "helmet_predictions.db"
IMAGE_SIZE = 224

# These are the previously reported held-out test-set results. They are shown
# as fixed evaluation metrics; they are NOT recalculated for an individual upload.
HELD_OUT_METRICS = {
    "accuracy": 99.90,
    "precision": 99.90,
    "recall": 99.89,
    "f1": 99.90,
    "images": 2876,
}

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SOURCE_OPTIONS = [
    "External / Internet image",
    "Webcam / real-world camera",
    "Original held-out test-set image",
    "Other / demo image",
]
GROUND_TRUTH_OPTIONS = ["Not verified / unknown", "PROPER", "IMPROPER", "NO HELMET"]
# Below UNDETERMINED_THRESHOLD the app reports "Unable to determine" instead of forcing a class;
# between the two thresholds the result is shown with a manual-review warning.
UNDETERMINED_THRESHOLD = hl.UNDETERMINED_THRESHOLD
REVIEW_THRESHOLD = hl.REVIEW_THRESHOLD  # advisory only; it does not detect all out-of-distribution images

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="Helmet Wearing Detection | MCA Project",
    page_icon=str(ROOT_DIR / "dashboard-icon.svg"),
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(f"<style>{dashboard_stylesheet()}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# SQLite database helpers
# ---------------------------------------------------------------------------
@contextmanager
def connect_db():
    """Open and reliably close a SQLite connection for one operation."""
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with connect_db() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                filename TEXT NOT NULL,
                stored_image_path TEXT,
                image_sha256 TEXT NOT NULL,
                image_source TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                proper_probability REAL,
                improper_probability REAL,
                ground_truth TEXT,
                is_correct INTEGER,
                inference_ms REAL NOT NULL,
                device TEXT NOT NULL,
                model_file TEXT NOT NULL
            )
            """
        )
        # Migration: older databases have no NO HELMET probability column. Existing rows are kept.
        existing_columns = {row["name"] for row in conn.execute("PRAGMA table_info(predictions)").fetchall()}
        if "no_helmet_probability" not in existing_columns:
            conn.execute("ALTER TABLE predictions ADD COLUMN no_helmet_probability REAL")
        conn.commit()


def save_uploaded_copy(file_bytes: bytes, original_name: str, digest: str) -> str:
    """Save an app-owned copy, separate from the research dataset."""
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        suffix = ".jpg"
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(original_name).name).strip("._")
    if not safe_name:
        safe_name = "uploaded_image" + suffix
    unique_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}_{safe_name}"
    destination = UPLOADS_DIR / unique_name
    destination.write_bytes(file_bytes)
    return str(destination.relative_to(ROOT_DIR))


def insert_prediction(record: dict[str, Any]) -> None:
    with connect_db() as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                timestamp, filename, stored_image_path, image_sha256, image_source,
                predicted_class, confidence, proper_probability, improper_probability,
                ground_truth, is_correct, inference_ms, device, model_file,
                no_helmet_probability
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["timestamp"], record["filename"], record["stored_image_path"],
                record["image_sha256"], record["image_source"], record["predicted_class"],
                record["confidence"], record["proper_probability"],
                record["improper_probability"], record["ground_truth"],
                record["is_correct"], record["inference_ms"], record["device"],
                record["model_file"], record.get("no_helmet_probability"),
            ),
        )
        conn.commit()


def read_history(limit: int = 500) -> pd.DataFrame:
    with connect_db() as conn:
        df = pd.read_sql_query(
            """
            SELECT id, timestamp, filename, image_source, predicted_class,
                   ROUND(confidence, 2) AS confidence_percent,
                   ground_truth,
                   CASE WHEN is_correct = 1 THEN 'Correct'
                        WHEN is_correct = 0 THEN 'Incorrect'
                        ELSE 'Not verified' END AS verification,
                   ROUND(inference_ms, 2) AS inference_ms,
                   device, stored_image_path
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=(limit,),
        )
    return df


def labeled_metrics(source: str | None = None) -> dict[str, Any]:
    """Calculate metrics only from records with a user-verified ground-truth label.

    Macro precision/recall/F1 are averaged across the classes (PROPER, IMPROPER,
    NO HELMET) that occur as verified ground truth. Values are percentages.
    An "UNABLE TO DETERMINE" prediction counts as not correct. An empty set
    returns None for metric values, not a fabricated 0%.
    """
    sql = "SELECT predicted_class, ground_truth, is_correct FROM predictions WHERE ground_truth IS NOT NULL AND is_correct IS NOT NULL"
    args: tuple[Any, ...] = ()
    if source == "__REAL_WORLD__":
        sql += " AND image_source IN (?, ?)"
        args = ("External / Internet image", "Webcam / real-world camera")
    elif source is not None:
        sql += " AND image_source = ?"
        args = (source,)
    with connect_db() as conn:
        rows = conn.execute(sql, args).fetchall()

    return hl.compute_metrics([dict(row) for row in rows])


def clear_history_and_saved_copies() -> int:
    """Delete only app-generated prediction records and copies under data/uploads."""
    deleted_files = 0
    with connect_db() as conn:
        rows = conn.execute("SELECT stored_image_path FROM predictions").fetchall()
        conn.execute("DELETE FROM predictions")
        conn.commit()
    uploads_root = UPLOADS_DIR.resolve()
    for row in rows:
        stored = row["stored_image_path"]
        if not stored:
            continue
        candidate = (ROOT_DIR / stored).resolve()
        try:
            if candidate.is_relative_to(uploads_root) and candidate.is_file():
                candidate.unlink()
                deleted_files += 1
        except (OSError, ValueError):
            pass
    return deleted_files


init_db()


# ---------------------------------------------------------------------------
# Model loading and inference
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.is_file():
        return None, f"Model not found: {MODEL_PATH}"
    try:
        model = YOLO(str(MODEL_PATH), task="classify")
        return model, None
    except Exception as exc:  # display a useful message in the UI
        return None, f"Could not load the trained model: {exc}"


@st.cache_resource(show_spinner=False)
def load_person_model(path: str, checkpoint_identity: tuple[int, int]):
    try:
        model = YOLO(path, task="detect")
        if model.task != "detect" or not any(str(name).strip().lower() == "person" for name in model.names.values()):
            raise ValueError("The checkpoint must be a detector with a person class.")
        return model, None
    except Exception as exc:
        return None, f"Could not load the person detector: {exc}"


@st.cache_resource(show_spinner=False)
def load_head_status(implementation_key: tuple[int, str]):
    return HeadStatus(MODEL_PATH.parent)


@st.cache_resource(show_spinner=False)
def load_bicycle_screen(implementation_key: tuple[int, str]):
    return BicycleHelmetScreen(MODEL_PATH.parent)


def implementation_key(model_class):
    definition = Path(inspect.getfile(model_class)).read_bytes()
    return id(model_class), hashlib.sha256(definition).hexdigest()


def current_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def class_name_for(model: YOLO, index: int) -> str:
    """Canonical class key (PROPER / IMPROPER / NO_HELMET) for a model class index."""
    names = model.names
    raw_name = names[index] if not isinstance(names, dict) else names.get(index, names.get(str(index), str(index)))
    return hl.canonical_class(raw_name)


def model_supports_no_helmet(model: YOLO) -> bool:
    return hl.supports_no_helmet([class_name_for(model, i) for i in range(len(model.names))])


def run_inference(model: YOLO, image: Image.Image, threshold: float = UNDETERMINED_THRESHOLD) -> dict[str, Any]:
    """Predict with the trained model and convert its real probabilities to a decision.

    No label is ever hard-coded: the decision comes from the model's own output.
    If the top probability is below UNDETERMINED_THRESHOLD the result is
    "UNABLE TO DETERMINE" instead of forcing the image into a class.
    """
    rgb_image = hl.preprocess(ImageOps.exif_transpose(image).convert("RGB"))
    device = current_device()
    started = time.perf_counter()
    results = model.predict(
        source=rgb_image,
        imgsz=IMAGE_SIZE,
        verbose=False,
        device=device,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    result = results[0]
    if result.probs is None:
        raise RuntimeError("The loaded model did not return classification probabilities.")

    prob_vector = result.probs.data.detach().cpu().tolist()
    raw_names = [model.names[i] if isinstance(model.names, dict) else model.names[i] for i in range(len(prob_vector))]
    probability_by_class = hl.probabilities_by_class(prob_vector, raw_names)
    verdict = hl.decide(probability_by_class, threshold)
    return {
        "decision": verdict["decision"],
        "predicted_class": hl.STORED_LABEL.get(verdict["decision"], verdict["decision"]),
        "top_class": verdict["top_class"],
        "confidence": verdict["confidence"],
        "margin": verdict["margin"],
        "probabilities": probability_by_class,
        "inference_ms": elapsed_ms,
        "device": device,
        "supports_no_helmet": hl.supports_no_helmet(list(probability_by_class)),
    }


def metric_card(value: str, label: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-value">{value}</div>'
        f'<div class="metric-label">{label}</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Header and model status
# ---------------------------------------------------------------------------
st.markdown(dashboard_header(), unsafe_allow_html=True)

with st.spinner("Loading your existing trained model…"):
    model, model_error = load_model()

if model_error:
    st.error(model_error)
    st.info("Check that your existing trained model is present at `model/best.pt`. This app does not train or replace it.")
    st.stop()

st.markdown(
    f'<div class="runtime-status" role="status"><span></span>Model ready'
    f'<span class="runtime-divider"></span>{current_device().upper()} inference</div>',
    unsafe_allow_html=True,
)

# Validate class names so a wrong/mismatched model is visible instead of hidden.
model_class_names = {class_name_for(model, i) for i in range(len(model.names))}
if len(model_class_names) != len(model.names):
    model_class_names = set()
fit_only_mode = model_class_names == {hl.PROPER, hl.IMPROPER}
MODEL_HAS_NO_HELMET = model_supports_no_helmet(model)
try:
    person_file = PERSON_MODEL_PATH.stat()
except OSError:
    person_model, person_error = None, "Person detection is unavailable. Install model/person.pt in the project folder."
else:
    person_model, person_error = load_person_model(
        str(PERSON_MODEL_PATH), (person_file.st_mtime_ns, person_file.st_size)
    )
if person_error:
    st.warning(person_error)
if not {"PROPER", "IMPROPER"}.issubset(model_class_names):
    st.warning(
        "The loaded model's class names are " + ", ".join(sorted(model_class_names))
        + ". This app expects PROPER and IMPROPER (and NO_HELMET for 3-class detection). Please verify that `model/best.pt` is the correct trained checkpoint."
    )

predict_tab, history_tab, metrics_tab = st.tabs(["Analyze image", "History", "Model metrics"])


# ---------------------------------------------------------------------------
# Analyze image tab
# ---------------------------------------------------------------------------
def predict_scene(image, *, check_orientation=True):
    device = current_device()
    head_model = None
    if fit_only_mode:
        head_model = load_head_status(implementation_key(HeadStatus))
    screen = screen_image(person_model, image, device, model_class_names, head_status=head_model, allow_group=True)
    if screen and "people" in screen:
        people = []
        matched_helmets = head_model.group_helmets(image, screen["people"], device) if head_model else {}
        for index, (left, top, right, bottom) in enumerate(screen["people"], start=1):
            crop = image.crop((max(0, left), max(0, top), min(image.width, right), min(image.height, bottom)))
            if index - 1 in matched_helmets:
                upper_body = crop.crop((0, 0, crop.width, max(1, round(crop.height * 0.65))))
                label = ("POSSIBLE NO HELMET" if load_bicycle_screen(implementation_key(BicycleHelmetScreen)).favors_bare_head(upper_body)
                         else "HELMET DETECTED")
            elif head_model and min(crop.size) >= 40:
                status, _, _ = head_model.classify(crop, (0, 0, *crop.size), device)
                label = {
                    "helmet": "HELMET DETECTED",
                    "bare": "POSSIBLE NO HELMET",
                    "unknown": "UNABLE TO DETERMINE",
                }[status]
            elif head_model or min(crop.size) < 40:
                label = "UNABLE TO DETERMINE"
            else:
                label = result_label(predict_fit(crop, None))
            people.append({"Person (left to right)": index, "Result": label})
        if all(row["Result"] == "UNABLE TO DETERMINE" for row in people):
            return {"screening": "UNABLE TO DETERMINE",
                    "reason": "The detector found multiple possible people, but helmet status could not be verified.",
                    "people": people}
        summary = " | ".join(f"{row['Person (left to right)']}: {row['Result']}" for row in people)
        return {"screening": "MULTIPLE PEOPLE", "reason": summary, "people": people}
    result = predict_fit(image, screen)
    if check_orientation and result_label(result) in {"UNABLE TO DETERMINE", "HELMET DETECTED", "INVALID IMAGE"}:
        alternatives = []
        if image.width > image.height:
            for turn in (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270):
                oriented = predict_scene(image.transpose(turn), check_orientation=False)
                if oriented.get("decision") in {hl.PROPER, hl.IMPROPER}:
                    alternatives.append(oriented)
        if not alternatives and result_label(result) != "INVALID IMAGE":
            for degrees in (-30, 30):
                view = image.rotate(degrees, Image.Resampling.BICUBIC, expand=True, fillcolor=(114, 114, 114))
                oriented = predict_scene(view, check_orientation=False)
                if oriented.get("decision") in {hl.PROPER, hl.IMPROPER}:
                    alternatives.append(oriented)
        if alternatives and len({item["decision"] for item in alternatives}) == 1:
            result = max(alternatives, key=lambda item: item["confidence"])
            result["orientation_corrected"] = True
    return result


def result_label(item):
    return item.get("screening") or item["predicted_class"]


def predict_fit(image, screen):
    if screen and "screening" in screen:
        return screen
    if screen and screen["head_status"] == "unknown":
        return {"screening": "UNABLE TO DETERMINE", "reason": "Helmet presence could not be verified for this person."}
    if screen and screen.get("head_status") == "helmet" and load_bicycle_screen(implementation_key(BicycleHelmetScreen)).matches(image):
        return {
            "screening": "BICYCLE HELMET DETECTED",
            "reason": "A bicycle helmet appears to be worn. Fit and strap fastening could not be verified by the motorcycle fit model.",
        }
    threshold = REVIEW_THRESHOLD if fit_only_mode else UNDETERMINED_THRESHOLD
    if screen and screen.get("head_status") == "bare":
        return {"decision": hl.NO_HELMET, "predicted_class": hl.STORED_LABEL[hl.NO_HELMET],
                "confidence": screen["score"] * 100, "probabilities": {}, "device": current_device()}
    return run_inference(model, screen["crop"] if screen else image, threshold)


def analyze_upload(uploaded_file, image, file_bytes, image_hash, source, ground_truth_choice, current_signature):
    started = time.perf_counter()
    result = predict_scene(image)
    if "screening" in result:
        return {**result, "signature": current_signature}
    threshold = REVIEW_THRESHOLD if fit_only_mode else UNDETERMINED_THRESHOLD
    result["inference_ms"] = (time.perf_counter() - started) * 1000
    result["decision_threshold"] = threshold
    result["fit_only"] = fit_only_mode
    verified_ground_truth = None if ground_truth_choice == "Not verified / unknown" else ground_truth_choice
    is_correct = None if verified_ground_truth is None else int(result["predicted_class"] == verified_ground_truth)
    try:
        stored_path = save_uploaded_copy(file_bytes, uploaded_file.name, image_hash)
        record = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "filename": Path(uploaded_file.name).name,
            "stored_image_path": stored_path,
            "image_sha256": image_hash,
            "image_source": source,
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "proper_probability": result["probabilities"].get(hl.PROPER),
            "improper_probability": result["probabilities"].get(hl.IMPROPER),
            "no_helmet_probability": result["probabilities"].get(hl.NO_HELMET),
            "ground_truth": verified_ground_truth,
            "is_correct": is_correct,
            "inference_ms": result["inference_ms"],
            "device": result["device"],
            "model_file": "head-status.pt" if not result["probabilities"] else MODEL_PATH.name,
        }
        insert_prediction(record)
        result["saved_to_database"] = True
        result["saved_image_path"] = stored_path
    except Exception as db_error:
        result["saved_to_database"] = False
        result["database_error"] = str(db_error)
    result["filename"] = Path(uploaded_file.name).name
    result["image_hash"] = image_hash
    result["signature"] = current_signature
    result["image_source"] = source
    result["ground_truth"] = verified_ground_truth
    return result


with predict_tab:
    left, right = st.columns([1, 1], gap="medium")

    with left.container(border=True, key="analysis_input"):
        st.markdown(section_title("upload", "Upload an image"), unsafe_allow_html=True)
        input_method = st.radio(
            "Choose how to provide an image",
            ["Upload an image", "Take a webcam snapshot"],
            horizontal=True,
            key="helmet_input_method",
        )
        uploads = []
        if input_method == "Upload an image":
            uploads = st.file_uploader(
                "Choose one or more JPG, JPEG, PNG, or WEBP images",
                accept_multiple_files=True,
                type=["jpg", "jpeg", "png", "webp"],
                help="You can upload a downloaded internet image or a local image.",
                key="helmet_image_uploader",
            )
            uploaded_file = uploads[0] if len(uploads) == 1 else None
        else:
            uploaded_file = st.camera_input(
                "Take a photo of a rider wearing a helmet",
                key="helmet_camera_capture",
            )
            st.caption("This captures a still image from your browser camera; it is not continuous live CCTV monitoring.")

        st.caption("For a reliable fit check, use a sharp, well-lit image where the rider's helmet, chin strap, and fit are clearly visible. Blurry or obstructed images can produce misleading predictions.")

        is_batch = len(uploads) > 1
        image = None
        file_bytes = None
        image_hash = None
        input_error = None
        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            try:
                image = decode_image(file_bytes)
                image_hash = hashlib.sha256(file_bytes).hexdigest()
            except ImageInputError as exc:
                input_error = str(exc)
                st.caption("Choose a different file to continue.")

        with st.expander("Image source and verified label"):
            if input_method == "Take a webcam snapshot":
                source = "Webcam / real-world camera"
            else:
                upload_source_options = [
                    "External / Internet image",
                    "Original held-out test-set image",
                    "Other / demo image",
                ]
                source = st.selectbox(
                    "Image source",
                    upload_source_options,
                    index=0,
                    help="Choose External / Internet image for images gathered outside your original training/test folders.",
                    key="helmet_image_source_upload",
                )
            ground_truth_choice = GROUND_TRUTH_OPTIONS[0] if is_batch else st.selectbox(
                "Correct label (optional — select only if you have verified it)",
                GROUND_TRUTH_OPTIONS,
                index=0,
                help="This label is used to calculate accuracy on labeled uploads. Do not guess; leave it unverified if unsure.",
                key="helmet_ground_truth",
            )
        st.caption("For group photos, choose an image where each head is visible.")

        analyze_clicked = st.button(
            "Show results" if is_batch else "Analyze and Save Result",
            type="primary",
            disabled=(not is_batch and image is None),
            key="analyze_and_save_button",
        )

    current_signature = None
    if image_hash is not None:
        current_signature = hashlib.sha256(
            f"head-status-v9|{person_error}|{image_hash}|{source}|{ground_truth_choice}".encode("utf-8")
        ).hexdigest()

    analysis_error = None
    if analyze_clicked and is_batch:
        selection = (source, tuple(f.file_id for f in uploads))
        batch = st.session_state.get("helmet_batch")
        if batch is None or batch["selection"] != selection:
            batch = {"selection": selection, "rows": []}
            st.session_state["helmet_batch"] = batch
        rows = batch["rows"]
        progress = st.progress(len(rows) / len(uploads))
        for uploaded in uploads[len(rows):]:
            row = {"File": uploaded.name}
            try:
                raw = uploaded.getvalue()
                decoded = decode_image(raw)
                digest = hashlib.sha256(raw).hexdigest()
                item = analyze_upload(uploaded, decoded, raw, digest, source, GROUND_TRUTH_OPTIONS[0], digest)
                row.update({"Result": result_label(item),
                            "Confidence (%)": item.get("confidence"),
                            "Details": item.get("reason") or item.get("database_error", "")})
            except ImageInputError as exc:
                row.update({"Result": "INVALID IMAGE", "Details": str(exc)})
            except Exception as exc:
                row.update({"Result": "ERROR", "Details": str(exc)})
            rows.append(row)
            progress.progress(len(rows) / len(uploads), text=f"{len(rows)} of {len(uploads)} processed")
        progress.empty()
    elif analyze_clicked and image is not None:
        with st.spinner("Analyzing image"):
            try:
                st.session_state["helmet_last_prediction"] = analyze_upload(
                    uploaded_file, image, file_bytes, image_hash, source, ground_truth_choice, current_signature
                )
            except Exception as exc:
                st.session_state.pop("helmet_last_prediction", None)
                analysis_error = f"Prediction failed: {exc}"

    with right.container(border=True, key="analysis_output"):
        st.markdown(section_title("scan", "Prediction Result"), unsafe_allow_html=True)
        last = st.session_state.get("helmet_last_prediction")
        if is_batch:
            batch = st.session_state.get("helmet_batch")
            selection = (source, tuple(f.file_id for f in uploads))
            if batch and batch["selection"] == selection:
                st.dataframe(pd.DataFrame(batch["rows"]), hide_index=True, use_container_width=True)
            else:
                st.info(f"{len(uploads)} images selected. Click Show results to analyze them.")
            with st.expander(f"Preview uploaded images ({len(uploads)})", expanded=True):
                page_size = 12
                page_count = (len(uploads) + page_size - 1) // page_size
                page = st.number_input("Preview page", min_value=1, max_value=page_count, step=1, key=f"preview_page_{page_count}") if page_count > 1 else 1
                first = (page - 1) * page_size
                columns = st.columns(3)
                for offset, uploaded in enumerate(uploads[first:first + page_size]):
                    with columns[offset % 3]:
                        try:
                            preview = decode_image(uploaded.getvalue())
                            preview.thumbnail((220, 160))
                            st.image(preview, caption=f"{first + offset + 1}. {uploaded.name}")
                        except ImageInputError:
                            st.caption(f"{first + offset + 1}. {uploaded.name} — preview unavailable")

        elif analysis_error:
            st.error(analysis_error)
        elif input_error:
            st.markdown(
                f'<div class="result-panel result-invalid"><div class="result-heading">'
                f'{svg_icon("stop")}INVALID IMAGE</div>'
                f'<p class="result-confidence">{escape(input_error)}</p></div>',
                unsafe_allow_html=True,
            )
        elif last is None or current_signature is None or last.get("signature") != current_signature:
            heading = "Image ready to analyze" if image is not None else "Waiting for an image"
            message = ("Select Analyze and Save Result to start." if image is not None else
                       "Upload a photo or take a webcam snapshot to see your results here.")
            st.markdown(
                f'<div class="result-empty"><div class="empty-icon">{svg_icon("scan")}</div>'
                f'<strong>{heading}</strong><p>{message}</p></div>',
                unsafe_allow_html=True,
            )
        elif last.get("screening"):
            invalid = last["screening"] == "INVALID IMAGE"
            css_class, icon = ("result-invalid", "stop") if invalid else ("result-unknown", "question")
            st.markdown(
                f'<div class="result-panel {css_class}"><div class="result-heading">'
                f'{svg_icon(icon)}{escape(last["screening"])}</div>'
                f'<p class="result-confidence">{escape(last["reason"])}</p></div>',
                unsafe_allow_html=True,
            )
            if last.get("people"):
                st.dataframe(pd.DataFrame(last["people"]), hide_index=True, use_container_width=True)
            st.caption("Screening results are excluded from prediction history.")
        else:
            pred_class = last["predicted_class"]
            decision = last.get("decision") or hl.FROM_STORED_LABEL.get(pred_class, pred_class)
            confidence = float(last["confidence"])
            css_class, icon = {
                hl.PROPER: ("result-proper", "check"),
                hl.IMPROPER: ("result-improper", "warning"),
                hl.NO_HELMET: ("result-nohelmet", "stop"),
                hl.UNDETERMINED: ("result-unknown", "question"),
            }.get(decision, ("result-unknown", "question"))
            st.markdown(
                f'<div class="result-panel {css_class}">'
                f'<div class="result-heading">{svg_icon(icon)}{pred_class}</div>'
                f'<p class="result-confidence"><strong>Model prediction: {hl.DISPLAY_MESSAGE.get(decision, pred_class)}</strong></p>'
                f'<p class="result-confidence">Model confidence (not verified accuracy): <strong>{confidence:.2f}%</strong></p>'
                f'<p class="result-confidence">Inference time: <strong>{last["inference_ms"]:.1f} ms</strong></p>'
                f'<p class="result-confidence">Runtime device: <strong>{last["device"].upper()}</strong></p></div>',
                unsafe_allow_html=True,
            )
            probs = last.get("probabilities", {})
            if not probs:
                st.caption("Bare head detected by the head-status model.")
            elif last.get("supports_no_helmet", MODEL_HAS_NO_HELMET):
                c1, c2, c3 = st.columns(3)
                c1.metric("PROPER probability", f"{probs.get(hl.PROPER, 0.0):.2f}%")
                c2.metric("IMPROPER probability", f"{probs.get(hl.IMPROPER, 0.0):.2f}%")
                c3.metric("NO HELMET probability", f"{probs.get(hl.NO_HELMET, 0.0):.2f}%")
            else:
                c1, c2 = st.columns(2)
                c1.metric("PROPER probability", f"{probs.get(hl.PROPER, 0.0):.2f}%")
                c2.metric("IMPROPER probability", f"{probs.get(hl.IMPROPER, 0.0):.2f}%")

            if decision == hl.UNDETERMINED:
                top_label = hl.STORED_LABEL.get(last.get("top_class"), last.get("top_class"))
                st.warning(
                    f"The model's highest probability ({confidence:.2f}% for {top_label}) is below the "
                    f"{last.get('decision_threshold', UNDETERMINED_THRESHOLD):.0f}% decision threshold. "
                    "Try a clearer, closer image of the person's head, or review it manually."
                )
            elif confidence < REVIEW_THRESHOLD:
                st.warning(f"Confidence is below {REVIEW_THRESHOLD:.0f}%. Manual review is recommended.")
            else:
                st.warning("A confident prediction can still be wrong, especially on unfamiliar internet images. Verify the actual helmet fit manually.")
            if last.get("orientation_corrected"):
                st.caption("Analyzed after rotating the uploaded image.")
            if last.get("fit_only") and probs:
                st.caption("Helmet presence checked before fit classification.")

            if last.get("ground_truth"):
                if last["predicted_class"] == last["ground_truth"]:
                    st.success(f"Verified label: {last['ground_truth']} — this prediction matches the label you supplied.")
                else:
                    st.error(f"Verified label: {last['ground_truth']} — this prediction does not match the label you supplied.")
            else:
                st.info("This image has not been verified against a known correct label, so it is not included in calculated upload accuracy.")

            # Browser speech is user-triggered so it does not autoplay unexpectedly.
            speech_text = hl.SPEECH_MESSAGE.get(decision, "The helmet status could not be determined.")
            speech_json = json.dumps(speech_text)
            components.html(
                f"""<div style="font-family:Arial,sans-serif;padding:4px 0;">
                <button id="hgSpeak" style="display:inline-flex;align-items:center;gap:8px;padding:6px 10px;border:1px solid #cdd5dd;border-radius:6px;background:#fff;color:#202a33;"
                  onclick='(function(){{if ("speechSynthesis" in window) {{speechSynthesis.cancel(); var u=new SpeechSynthesisUtterance({speech_json}); speechSynthesis.speak(u);}} else {{document.getElementById("hgSpeakMsg").textContent="Speech is not supported by this browser.";}}}})()'>{svg_icon("speaker")} Speak prediction</button>
                <span id="hgSpeakMsg" style="margin-left:8px;font-size:12px;"></span></div>""",
                height=48,
            )

            if last.get("saved_to_database"):
                st.success("Prediction history and an app-owned image copy were saved locally.")
            else:
                st.error("Prediction worked, but saving to the database failed: " + last.get("database_error", "unknown database error"))

        if image is not None:
            st.image(image, use_container_width=True)

    st.caption(
        "The app checks detected people individually. "
        "Confidence describes the model output. Accuracy requires verified labels."
    )


# ---------------------------------------------------------------------------
# History tab
# ---------------------------------------------------------------------------
with history_tab:
    st.markdown(section_title("history", "Saved prediction history"), unsafe_allow_html=True)
    history_df = read_history()
    if history_df.empty:
        st.info("No prediction records have been saved yet. Analyze an image to create the first record.")
    else:
        st.write(f"Saved records shown: **{len(history_df)}** (latest 500).")
        export_df = history_df.drop(columns=["stored_image_path"], errors="ignore")
        st.download_button(
            "Download history as CSV",
            data=export_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="helmet_prediction_history.csv",
            mime="text/csv",
        )
        st.dataframe(export_df, use_container_width=True, hide_index=True)

        st.markdown("#### Verify a saved prediction")
        history_ids = history_df["id"].astype(int).tolist()
        selected_id = st.selectbox("Choose record ID", history_ids, key="verify_record_id")
        selected_row = history_df.loc[history_df["id"] == selected_id].iloc[0]
        st.caption(f"File: {selected_row['filename']} · Predicted: {selected_row['predicted_class']}")
        verified_label = st.selectbox(
            "Confirmed correct label for this record",
            ["Keep current label / leave unverified", "PROPER", "IMPROPER", "NO HELMET"],
            key="verify_saved_label",
        )
        if st.button("Save verified label", key="save_verified_label_btn"):
            if verified_label == "Keep current label / leave unverified":
                with connect_db() as conn:
                    conn.execute("UPDATE predictions SET ground_truth=NULL, is_correct=NULL WHERE id=?", (int(selected_id),))
                    conn.commit()
                st.success("Record marked as unverified.")
            else:
                with connect_db() as conn:
                    conn.execute(
                        "UPDATE predictions SET ground_truth=?, is_correct=CASE WHEN predicted_class=? THEN 1 ELSE 0 END WHERE id=?",
                        (verified_label, verified_label, int(selected_id)),
                    )
                    conn.commit()
                st.success("Verified label saved. Labeled-upload accuracy has been updated.")
            st.rerun()

        st.divider()
        st.markdown("#### Clear saved app history")
        st.warning("This deletes only the app's prediction records and image copies in data/uploads. It does not delete or change model/best.pt or your original research dataset.")
        confirm_delete = st.checkbox("I understand and want to delete the saved app history", key="confirm_clear_history")
        if st.button("Delete all saved history", disabled=not confirm_delete, key="clear_history_button"):
            deleted_count = clear_history_and_saved_copies()
            st.session_state.pop("helmet_last_prediction", None)
            st.success(f"History cleared. Deleted {deleted_count} saved image copies. Your trained model and original dataset were not changed.")
            st.rerun()


# ---------------------------------------------------------------------------
# Metrics and interpretation tab
# ---------------------------------------------------------------------------
with metrics_tab:
    st.markdown(section_title("chart", "Held-out test-set performance"), unsafe_allow_html=True)
    st.caption("These are fixed values from your previously reported evaluation of 2,876 held-out test images. Uploading another image does not change them.")
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        metric_card(f"{HELD_OUT_METRICS['accuracy']:.2f}%", "Held-out test accuracy")
    with m2:
        metric_card(f"{HELD_OUT_METRICS['precision']:.2f}%", "Macro precision")
    with m3:
        metric_card(f"{HELD_OUT_METRICS['recall']:.2f}%", "Macro recall")
    with m4:
        metric_card(f"{HELD_OUT_METRICS['f1']:.2f}%", "Macro F1-score")

    st.markdown("#### Accuracy, precision, recall and F1 on verified real-world images")
    st.caption("These metrics combine verified internet images and webcam snapshots. They change only after the correct label is provided and saved. Do not guess labels.")
    ext = labeled_metrics("__REAL_WORLD__")
    e1, e2, e3, e4 = st.columns(4, gap="medium")
    with e1:
        metric_card("—" if ext["accuracy"] is None else f"{ext['accuracy']:.2f}%", "External accuracy")
    with e2:
        metric_card("—" if ext["macro_precision"] is None else f"{ext['macro_precision']:.2f}%", "External macro precision")
    with e3:
        metric_card("—" if ext["macro_recall"] is None else f"{ext['macro_recall']:.2f}%", "External macro recall")
    with e4:
        metric_card("—" if ext["macro_f1"] is None else f"{ext['macro_f1']:.2f}%", "External macro F1-score")
    st.caption(f"Verified external images: {ext['n']} · Correct predictions: {ext['correct']} / {ext['n']}")
    if ext["n"] == 0:
        st.info("No verified real-world labels have been saved yet. Analyze internet images or webcam snapshots and provide each correct label only when you have checked it. Metrics will then be calculated from those labeled records.")
    else:
        st.markdown("#### Confusion matrix — verified external images")
        ext_cm = pd.DataFrame(
            ext["confusion_matrix"],
            index=[f"Actual {label}" for label in ext["row_labels"]],
            columns=[f"Predicted {label}" for label in ext["col_labels"]],
        )
        st.dataframe(ext_cm, use_container_width=True)
        st.caption("Macro precision/recall/F1 average only the classes that have at least one verified image. UNABLE TO DETERMINE counts as not correct.")

    st.markdown("#### Confusion matrix from your existing held-out evaluation")
    st.write("Rows = actual class; columns = predicted class.")
    cm_df = pd.DataFrame(
        [[1454, 0], [3, 1419]],
        index=["Actual IMPROPER", "Actual PROPER"],
        columns=["Predicted IMPROPER", "Predicted PROPER"],
    )
    st.dataframe(cm_df, use_container_width=True)
    st.caption("Counts shown: 1,454 IMPROPER correctly classified, 1,419 PROPER correctly classified, 3 PROPER images classified as IMPROPER, and 0 IMPROPER images classified as PROPER.")

    st.markdown("#### What the numbers mean")
    st.markdown(
        "- **Prediction:** the class selected by the model for one image.\n"
        "- **Confidence:** the model's predicted probability for that selected class; it is not a guarantee of correctness.\n"
        "- **Held-out test accuracy:** how many predictions were correct on the original labeled test set.\n"
        "- **Real-world accuracy, macro precision, macro recall and macro F1:** calculated from verified internet images and webcam snapshots; updated when verified labels are saved.\n"
        "- **Prediction history:** saved in a local SQLite database at `data/helmet_predictions.db`; copies of analyzed uploads are stored in `data/uploads/`."
    )

st.markdown(dashboard_footer(), unsafe_allow_html=True)
