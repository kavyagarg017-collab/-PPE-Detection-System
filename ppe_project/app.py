"""Refinery PPE Violation Monitor - web app.   Run:  streamlit run app.py"""
import io
import os
import tempfile
import time
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from ppe_engine import analyze_video

HERE = Path(__file__).parent
st.set_page_config(page_title="PPE Violation Monitor", page_icon="🦺", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_model(path):
    from ultralytics import YOLO
    return YOLO(path)


def load_cfg(path):
    return yaml.safe_load(open(path))


# ---------------- sidebar ----------------
st.sidebar.title("Settings")
weights = st.sidebar.text_input("Model file", str(HERE / "best.pt"))
cfg_path = st.sidebar.text_input("Rules file", str(HERE / "ppe_config.yaml"))
cfg = load_cfg(cfg_path) if os.path.exists(cfg_path) else None

speed = st.sidebar.select_slider(
    "Speed vs accuracy", options=["Most accurate", "Balanced", "Fast", "Fastest"], value="Balanced",
    help="Fast modes check fewer frames per second. Good for a first look.")
stride = {"Most accurate": 1, "Balanced": 3, "Fast": 5, "Fastest": 8}[speed]
if cfg:
    cfg["conf"] = st.sidebar.slider("Detection confidence", 0.10, 0.90, float(cfg["conf"]), 0.05)
    cfg["violation_seconds"] = st.sidebar.slider(
        "Seconds an item must be missing", 0.5, 5.0, float(cfg["violation_seconds"]), 0.5)
    cfg["cooldown_seconds"] = st.sidebar.slider(
        "Don't repeat the same alert for (sec)", 5, 120, int(cfg["cooldown_seconds"]), 5)
    st.sidebar.markdown("**Rules checked**")
    for rule in cfg["required_ppe"].values():
        st.sidebar.markdown(f"- {rule['label'].replace('No ', '')}")
save_video = st.sidebar.checkbox("Also save annotated video (slower)", value=False)

# ---------------- main ----------------
st.title("🦺 PPE Violation Monitor")
st.caption("Upload a video. The system finds people without required safety gear and "
           "saves a snapshot at the exact second it happens.")

problems = []
if not os.path.exists(weights):
    problems.append(f"Model file not found: `{weights}`. Put best.pt next to app.py.")
if cfg is None:
    problems.append(f"Rules file not found: `{cfg_path}`.")
for p in problems:
    st.error(p)

up = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])
run = st.button("Start detection", type="primary", disabled=bool(problems) or up is None)

if run and up is not None:
    tmp = tempfile.mkdtemp()
    vpath = os.path.join(tmp, up.name.replace(" ", "_"))
    with open(vpath, "wb") as f:
        f.write(up.getbuffer())
    out_dir = str(HERE / "web_output" / time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)

    model = load_model(weights)
    bar = st.progress(0.0, text="Starting...")
    preview = st.empty()
    started = time.time()

    def on_progress(frac, t, n):
        bar.progress(frac, text=f"Analysing... video time {int(t//60):02d}:{int(t%60):02d} "
                                f"| violations found: {n}")

    def on_preview(img):
        preview.image(img[:, :, ::-1], caption="Live view", width="stretch")

    try:
        rows, info = analyze_video(vpath, model, cfg, out_dir, stride=stride,
                                   save_video=save_video, progress_cb=on_progress,
                                   preview_cb=on_preview)
        st.session_state["result"] = {"rows": rows, "info": info, "dir": out_dir,
                                      "took": time.time() - started,
                                      "video": save_video}
    except Exception as e:  # show a readable message instead of a crash
        st.session_state.pop("result", None)
        st.error(f"Could not process the video: {e}")
    bar.empty()
    preview.empty()

res = st.session_state.get("result")
if res:
    rows, info, out_dir = res["rows"], res["info"], res["dir"]
    df = pd.DataFrame(rows)

    st.success(f"Finished in {res['took']:.0f} s. Video length {info['duration']:.0f} s "
               f"({info['frames']} frames).")
    c1, c2, c3 = st.columns(3)
    c1.metric("Violations found", len(df))
    c2.metric("People involved", df["Person ID"].nunique() if len(df) else 0)
    c3.metric("Violation types", df["Violation"].nunique() if len(df) else 0)

    if df.empty:
        st.info("No violations were found in this video.")
    else:
        types = sorted(df["Violation"].unique())
        chosen = st.multiselect("Filter by violation", types, default=types)
        view = df[df["Violation"].isin(chosen)].reset_index(drop=True)

        st.subheader("Violation log")
        st.dataframe(view.drop(columns=["Snapshot"]), width="stretch", hide_index=True)

        st.subheader("Snapshots")
        cols = st.columns(3)
        for i, row in view.iterrows():
            path = os.path.join(out_dir, "snapshots", row["Snapshot"])
            with cols[i % 3]:
                st.image(path, caption=f"{row['Time']}  -  {row['Violation']}  (person {row['Person ID']})",
                         width="stretch")

        st.subheader("Download")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for fn in view["Snapshot"]:
                z.write(os.path.join(out_dir, "snapshots", fn), fn)
        d1, d2, d3 = st.columns(3)
        d1.download_button("Violation log (CSV)", view.to_csv(index=False).encode(),
                           "violations.csv", "text/csv")
        d2.download_button("All snapshots (ZIP)", buf.getvalue(), "snapshots.zip", "application/zip")
        vid = os.path.join(out_dir, "annotated.mp4")
        if res["video"] and os.path.exists(vid):
            d3.download_button("Annotated video", open(vid, "rb").read(), "annotated.mp4", "video/mp4")
    st.caption(f"Files are also saved in: {out_dir}")
