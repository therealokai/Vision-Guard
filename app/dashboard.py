"""VisionGuard dashboard (Streamlit). Talks only to the API (VG_API_URL), never loads the model itself.

Run: streamlit run app/dashboard.py   (API must be running: uvicorn src.service.api:app --port 8000)
"""
import base64
import os

import pandas as pd
import requests
import streamlit as st

API = os.environ.get("VG_API_URL", "http://localhost:8000")
st.set_page_config(page_title="VisionGuard AI", layout="wide")


def api(method, path, **kw):
    try:
        r = requests.request(method, f"{API}{path}", timeout=60, **kw)
    except requests.ConnectionError:
        st.error(f"API not reachable at {API}. Start it with `uvicorn src.service.api:app --port 8000`.")
        st.stop()
    return r


health = api("GET", "/health").json()
st.sidebar.title("VisionGuard AI")
st.sidebar.caption(f"Model **{health['model_version']}** · products: {', '.join(health['products'])}")
page = st.sidebar.radio("Page", ["Inspect", "History", "Monitoring", "About"])
token = st.sidebar.text_input("Reviewer token (for overrides)", type="password")

if page == "Inspect":
    st.header("Inspect a board")
    c1, c2 = st.columns([2, 1])
    up = c1.file_uploader("PCB image (PNG / JPEG / BMP, ≤ 20 MB)", type=["png", "jpg", "jpeg", "bmp"])
    product = c2.selectbox("Product profile", health["products"])
    image_id = c2.text_input("Image ID (optional; leave empty for a generated ID)")
    if up and st.button("Run inspection", type="primary"):
        data = {"product": product} | ({"image_id": image_id} if image_id else {})
        r = api("POST", "/predict", files={"file": (up.name, up.getvalue(), up.type)}, data=data)
        if r.status_code != 200:
            st.error(f"Rejected ({r.status_code}): {r.json().get('detail')}")
        else:
            st.session_state["last"] = r.json()
    res = st.session_state.get("last")
    if res:
        color = {"PASS": "green", "FAIL": "red", "REFER": "orange"}[res["verdict"]]
        a, b = st.columns([1, 1])
        a.markdown(f"## :{color}[{res['verdict']}]")
        a.metric("Calibrated defect probability", f"{res['score']:.3f}")
        t = res["threshold"]
        a.write(f"PASS < {t['t_low']:.3f} ≤ REFER < {t['t_high']:.3f} ≤ FAIL · model `{res['model_version']}` · "
                f"{res['latency_ms']:.0f} ms · ID `{res['image_id']}`")
        a.info(res["uncertainty_note"])
        b.image(base64.b64decode(res["heatmap"]), caption="Approximate heatmap (Grad-CAM × score)", width="stretch")
        b.caption(res["heatmap_note"])
        st.subheader("Reviewer decision")
        note = st.text_input("Note (optional)")
        o1, o2, o3 = st.columns(3)
        for col, verdict, label in ((o1, "defective", "Confirm DEFECTIVE"), (o2, "normal", "Confirm NORMAL")):
            if col.button(label):
                fr = api("POST", "/feedback", json={"image_id": res["image_id"], "reviewer_verdict": verdict, "note": note},
                         headers={"X-Reviewer-Token": token})
                if fr.status_code == 200:
                    st.success(f"Recorded by {fr.json()['reviewer']}")
                else:
                    st.error(f"Not recorded ({fr.status_code}): {fr.json().get('detail')}")
        rep = api("GET", f"/report/{res['image_id']}")
        o3.download_button("Download report (HTML)", rep.content, file_name=f"visionguard_{res['image_id']}.html", mime="text/html")

elif page == "History":
    st.header("Audit log")
    df = pd.DataFrame(api("GET", "/history", params={"limit": 500}).json())
    st.caption("Stored: image ID, SHA-256 of the file (no file names, no image pixels), model version, thresholds, score, "
               "verdict, latency, timestamp and reviewer feedback.")
    st.dataframe(df, width="stretch")

elif page == "Monitoring":
    st.header("Monitoring")
    m = api("GET", "/monitoring").json()
    c = st.columns(4)
    c[0].metric("Inspections", m["n_inspections"]); c[1].metric("With reviewer feedback", m["with_feedback"])
    c[2].metric("False accepts (feedback)", m["false_accepts"]); c[3].metric("False rejects (feedback)", m["false_rejects"])
    c = st.columns(4)
    c[0].metric("Latency p50 (ms)", f"{m['latency_ms_p50']:.0f}" if m["latency_ms_p50"] else "-")
    c[1].metric("Latency p95 (ms)", f"{m['latency_ms_p95']:.0f}" if m["latency_ms_p95"] else "-")
    psi = m["score_psi_recent_vs_reference"]
    c[2].metric("Score drift (PSI)", "-" if psi is None else f"{psi:.3f}")
    c[3].metric("Mean score recent / validation", f"{m['score_mean_recent'] or 0:.3f} / {m['score_mean_reference']:.3f}")
    st.caption(m["drift_rule"] + ". False accept/reject counts only cover inspections a reviewer has confirmed.")
    st.write("Verdicts:", m["verdicts"])
    h = pd.DataFrame(api("GET", "/history", params={"limit": 500}).json())
    if len(h):
        h["ts"] = pd.to_datetime(h["ts"])
        st.line_chart(h.sort_values("ts").set_index("ts")[["score"]], height=220)
        st.line_chart(h.sort_values("ts").set_index("ts")[["latency_ms"]], height=220)

else:
    st.header("About")
    st.markdown("""
VisionGuard AI turns a PCB image into a **PASS / FAIL / REFER** decision with a calibrated defect score,
an approximate heatmap and an audit record.

* **Supported:** VisA *pcb1* boards, validated camera setup only. Other products are rejected by the API.
* **REFER** means the model is uncertain: a quality engineer must decide.
* **Heatmaps are approximate** (Grad-CAM) and are not defect masks.
* **Robustness:** tested against bounded digital perturbations (see model card); no claim against physical tampering.
* **Data attribution:** VisA dataset by Amazon, licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
""")
