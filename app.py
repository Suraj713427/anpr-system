import os
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from anpr_pipeline import run_anpr

LOG_FILE = "parking_log.csv"

st.set_page_config(
    page_title="ANPR // Cyber-Vision Command Center",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM CYBER-HUD CSS ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700;800&family=Orbitron:wght@600;800&display=swap');

    .stApp {
        background: radial-gradient(circle at 15% 10%, #0f1c36 0%, #070b14 55%, #04070d 100%);
    }

    /* Top Cyber Banner */
    .hud-header {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(17, 24, 39, 0.78));
        border: 1px solid rgba(0, 245, 212, 0.35);
        box-shadow: 0 0 25px rgba(0, 245, 212, 0.12), inset 0 0 20px rgba(124, 58, 237, 0.08);
        border-radius: 14px;
        padding: 1.25rem 1.6rem;
        margin-bottom: 1.2rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .hud-title {
        font-family: 'Orbitron', sans-serif;
        font-size: 1.65rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00F5D4, #38BDF8, #A855F7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: 1px;
    }
    .hud-sub {
        color: #94A3B8;
        font-size: 0.88rem;
        margin-top: 0.25rem;
        font-family: 'JetBrains Mono', monospace;
    }
    .status-pill {
        background: rgba(0, 245, 212, 0.12);
        border: 1px solid #00F5D4;
        color: #00F5D4;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 700;
        box-shadow: 0 0 12px rgba(0, 245, 212, 0.25);
    }

    /* Stage Cards */
    .stage-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.12);
        border-left: 3px solid #00F5D4;
        color: #E2E8F0;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        font-weight: 700;
        padding: 0.3rem 0.75rem;
        border-radius: 0 6px 6px 0;
        margin-bottom: 0.6rem;
        letter-spacing: 0.5px;
    }

    /* Realistic Digital HSRP Plate Preview */
    .hsrp-wrapper {
        display: flex;
        justify-content: center;
        margin: 0.6rem 0 1rem 0;
    }
    .hsrp-plate {
        display: inline-flex;
        align-items: center;
        background: linear-gradient(180deg, #F8FAFC 0%, #E2E8F0 100%);
        border: 3px solid #0F172A;
        border-radius: 10px;
        box-shadow: 0 0 22px rgba(0, 245, 212, 0.35), 0 8px 20px rgba(0, 0, 0, 0.6);
        overflow: hidden;
        min-width: 290px;
    }
    .hsrp-ind {
        background: #1D4ED8;
        color: #FFFFFF;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 800;
        padding: 0.85rem 0.55rem;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        letter-spacing: 1px;
    }
    .hsrp-number {
        color: #090D16;
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.75rem;
        font-weight: 800;
        padding: 0.45rem 1.25rem;
        letter-spacing: 2.5px;
    }

    /* Metric Boxes */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.9), rgba(30, 41, 59, 0.55));
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.78rem !important;
        text-transform: uppercase;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #00F5D4 !important;
        font-family: 'Orbitron', sans-serif !important;
        font-size: 1.45rem !important;
    }

    /* Primary Action Button */
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #00F5D4, #38BDF8);
        color: #050811;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 800;
        border: none;
        border-radius: 8px;
        box-shadow: 0 0 18px rgba(0, 245, 212, 0.35);
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 0 26px rgba(0, 245, 212, 0.65);
        color: #050811;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Ensure ledger CSV exists
COLUMNS = ["Plate Number", "Vehicle Class", "Mode", "Timestamp", "Fee (INR)", "Confidence (%)"]
if not os.path.exists(LOG_FILE):
    pd.DataFrame(columns=COLUMNS).to_csv(LOG_FILE, index=False)

df_log = pd.read_csv(LOG_FILE)
for col in COLUMNS:
    if col not in df_log.columns:
        df_log[col] = ""

# --- SIDEBAR CONTROL CONSOLE ---
with st.sidebar:
    st.markdown("### ⚙️ GATE CONTROL CONSOLE")
    mode = st.selectbox("Gate Operation Mode", ["Toll Booth", "Parking Entry", "Parking Exit"])
    vehicle_class = st.selectbox(
        "Vehicle Category",
        ["Car / LMV", "2-Wheeler", "Commercial / Heavy", "Electric Vehicle (EV)"],
    )

    st.divider()
    st.markdown("### 🧠 VISION ENGINE")
    weights_path = st.text_input(
        "Custom YOLOv8 Weights (.pt)",
        value="",
        placeholder="e.g. best.pt (leave blank for OpenCV)",
    )
    detector_label = "YOLOv8 Neural Detector" if weights_path.strip() else "OpenCV Contour + EasyOCR"
    st.caption(f"Active Pipeline: **{detector_label}**")

    st.divider()
    st.markdown("### 💳 TARIFF MATRIX (INR)")
    toll_rates = {"Car / LMV": 60, "2-Wheeler": 30, "Commercial / Heavy": 140, "Electric Vehicle (EV)": 0}
    parking_rates = {"Car / LMV": 20, "2-Wheeler": 10, "Commercial / Heavy": 50, "Electric Vehicle (EV)": 10}
    st.dataframe(
        pd.DataFrame(
            {
                "Class": list(toll_rates.keys()),
                "Toll": list(toll_rates.values()),
                "Park/hr": list(parking_rates.values()),
            }
        ),
        hide_index=True,
        width="stretch",
    )

# --- TOP HUD BANNER ---
st.markdown(
    f"""
    <div class="hud-header">
        <div>
            <div class="hud-title">ANPR // VISION COMMAND CENTER</div>
            <div class="hud-sub">DETECT → ENHANCE (CLAHE) → SEGMENT (OTSU) → OCR TELEMETRY</div>
        </div>
        <div class="status-pill">● SYSTEM ONLINE | {mode.upper()}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- LIVE TELEMETRY KPI BAR ---
total_vehicles = len(df_log)
total_revenue = int(pd.to_numeric(df_log["Fee (INR)"], errors="coerce").fillna(0).sum())
avg_conf = (
    round(pd.to_numeric(df_log["Confidence (%)"], errors="coerce").dropna().mean(), 1)
    if total_vehicles > 0
    else 0.0
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Vehicles Processed", f"{total_vehicles}")
k2.metric("Revenue Collected", f"₹ {total_revenue}")
k3.metric("Avg OCR Confidence", f"{avg_conf}%")
k4.metric("Active Gate Mode", mode)

st.markdown("<br>", unsafe_allow_html=True)

# --- IMAGE UPLOAD & PIPELINE EXECUTION ---
uploaded_file = st.file_uploader(
    "📡 Drop or Browse Traffic / Vehicle Frame (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    pil_img = Image.open(uploaded_file).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    with st.spinner("⚡ Running multi-stage computer vision & OCR pipeline..."):
        result = run_anpr(img_bgr, yolo_weights=weights_path.strip() or None)

    col_main, col_stages = st.columns([1.45, 1], gap="large")

    with col_main:
        st.markdown('<div class="stage-badge">01 // LOCALIZATION & BOUNDING BOX</div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(result["annotated"], cv2.COLOR_BGR2RGB), width="stretch")

    with col_stages:
        st.markdown('<div class="stage-badge">02 // ROI CROP & EXTRACTION</div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(result["plate_crop"], cv2.COLOR_BGR2RGB), width="stretch")

        c_enh, c_seg = st.columns(2)
        with c_enh:
            st.markdown('<div class="stage-badge">03 // CLAHE</div>', unsafe_allow_html=True)
            st.image(result["enhanced"], clamp=True, width="stretch")
        with c_seg:
            st.markdown('<div class="stage-badge">04 // OTSU SEG</div>', unsafe_allow_html=True)
            st.image(result["segmented"], clamp=True, width="stretch")

    st.divider()

    # Digital HSRP Plate & Operator Verification
    detected_plate = result["plate_number"] or "UNREADABLE"
    fee = (
        toll_rates[vehicle_class]
        if mode == "Toll Booth"
        else (parking_rates[vehicle_class] if mode == "Parking Exit" else 0)
    )

    st.markdown(
        f"""
        <div class="hsrp-wrapper">
            <div class="hsrp-plate">
                <div class="hsrp-ind"><span>🔵</span><span>IND</span></div>
                <div class="hsrp-number">{detected_plate}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    r1, r2, r3 = st.columns([1.3, 1, 1])
    with r1:
        verified_plate = st.text_input(
            "Verified Registration Number (Editable Override)",
            value="" if detected_plate == "UNREADABLE" else detected_plate,
        ).upper().strip()
    with r2:
        st.metric("OCR Confidence", f"{result['confidence']}%")
    with r3:
        st.metric("Calculated Tariff", f"₹ {fee}")

    if verified_plate and st.button("✅ AUTHORIZE & LOG TO GATE LEDGER", type="primary", width="stretch"):
        new_row = {
            "Plate Number": verified_plate,
            "Vehicle Class": vehicle_class,
            "Mode": mode,
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Fee (INR)": fee,
            "Confidence (%)": result["confidence"],
        }
        df_log = pd.concat([df_log, pd.DataFrame([new_row])], ignore_index=True)
        df_log[COLUMNS].to_csv(LOG_FILE, index=False)
        st.toast(f"Logged {verified_plate} ({vehicle_class}) — ₹{fee}", icon="✅")
        st.rerun()

# --- LEDGER TABLE & EXPORT ---
st.divider()
head_l, head_r = st.columns([3, 1])
with head_l:
    st.markdown("### 📋 LIVE TOLL & PARKING TELEMETRY LOG")
with head_r:
    st.download_button(
        "⬇️ Export CSV Ledger",
        data=df_log[COLUMNS].to_csv(index=False).encode("utf-8"),
        file_name="anpr_gate_records.csv",
        mime="text/csv",
        width="stretch",
    )

st.dataframe(df_log[COLUMNS], hide_index=True, width="stretch")