"""Local inspection bench. Run with python -m streamlit run app.py."""

from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from opticore.data import MAX_BYTES, read_image
from opticore.inspect import ARTIFACT_VERSION, inspect, load_artifact

ARTIFACTS = Path("artifacts")
DATABASE = ARTIFACTS / "inspections.sqlite3"


def save_record(record):
    with sqlite3.connect(DATABASE) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS inspections (id TEXT PRIMARY KEY, record TEXT)")
        connection.execute(
            "INSERT INTO inspections VALUES (?, ?)", (record["id"], json.dumps(record))
        )


def history():
    if not DATABASE.exists():
        return []
    with sqlite3.connect(DATABASE) as connection:
        rows = connection.execute("SELECT record FROM inspections ORDER BY rowid DESC LIMIT 200")
        return [json.loads(row[0]) for row in rows]


@st.cache_resource
def model_for(path, artifact_hash):
    if path.stem == "patch":
        import torch

        torch.set_num_threads(2)
    return load_artifact(path)


def inspect_upload(upload, method):
    path = ARTIFACTS / f"{method}.npz"
    if not path.exists():
        st.error(f"Fit the {method} reference first: python -m opticore fit {method}")
        return None
    artifact_hash = sha256(path.read_bytes()).hexdigest()
    try:
        model, thresholds = model_for(path, artifact_hash)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        st.error(f"Could not load {path.name}: {error}")
        return None
    start = perf_counter()
    try:
        if upload.size > MAX_BYTES:
            raise ValueError("Image exceeds the 16 MB limit")
        raw = upload.getvalue()
        image = read_image(BytesIO(raw))
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        image = None
        result = {
            "score": None, "decision": "REVIEW", "reason": str(error),
            "regions": [], "affected_fraction": None,
        }
    else:
        result = inspect(model, thresholds, image)

    record = {
        "id": str(uuid4()), "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "category": "metal_nut", "file": upload.name,
        "image_sha256": sha256(raw).hexdigest() if image is not None else None,
        "method": method, "artifact_version": ARTIFACT_VERSION, "artifact_sha256": artifact_hash,
        **{key: result[key] for key in ("decision", "reason", "score", "affected_fraction")},
        "region_count": len(result["regions"]),
        "defect_area_px": sum(region["area_px"] for region in result["regions"]),
        "latency_ms": round((perf_counter() - start) * 1000, 1),
    }
    save_record(record)
    return record, image, result, thresholds.pixel


def render_result(record, image, result, pixel_threshold):
    st.subheader(record["decision"])
    st.caption(f"{record['file']} · {record['method']} · {record['reason']}")
    if image is None:
        return
    score, area, coverage = st.columns(3)
    score.metric("Anomaly score", f"{record['score']:.3f}")
    area.metric("Flagged area", f"{record['defect_area_px']:,} px")
    coverage.metric("Affected image", f"{record['affected_fraction']:.2%}")
    opacity = st.slider("Overlay opacity", 0.0, 1.0, 0.45)
    scaled = (255 * np.clip(result["heat"] / max(pixel_threshold * 2, 1e-6), 0, 1)).astype(np.uint8)
    colored = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image, 1 - opacity, colored, opacity, 0)
    original, heat, mask = st.columns(3)
    original.image(image, caption="Original")
    heat.image(overlay, caption="Anomaly heatmap")
    mask.image(result["mask"] * 255, caption="Defect mask")
    if result["regions"]:
        st.dataframe(result["regions"], hide_index=True)


st.set_page_config(page_title="OPTICORE", layout="wide")
st.title("OPTICORE")
inspection, records = st.tabs(["Inspect metal nut", "History"])
with inspection:
    method = st.selectbox("Reference model", ["patch", "radial"],
                          format_func={"patch": "ResNet18 patches", "radial": "Radial reference"}.get)
    upload = st.file_uploader("Inspection image", type=["png", "jpg", "jpeg"])
    if st.button("Run inspection", disabled=upload is None):
        st.session_state["result"] = inspect_upload(upload, method)
    if st.session_state.get("result"):
        render_result(*st.session_state["result"])
with records:
    selected = st.selectbox("Decision", ["All", "PASS", "REVIEW", "REJECT"])
    rows = [row for row in history() if selected == "All" or row["decision"] == selected]
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.caption("No matching inspections.")
