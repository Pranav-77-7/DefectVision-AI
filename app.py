"""
DefectVision AI — Industrial Defect Detection System
Main Streamlit Application
"""
import streamlit as st
import numpy as np
from PIL import Image
import io
import json
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(__file__))

from modules.database import initialize_db, register_user, login_user, save_inspection, get_user_history, get_user_stats
from modules.ui import (
    metric_card, result_badge, quality_gauge, confidence_bars,
    prediction_pie, history_table, defect_info_card, section_header
)

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DefectVision AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── Global Styles ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-primary: #0d1117;
        --bg-secondary: #161b27;
        --bg-card: #1e2433;
        --border: #2d3548;
        --text-primary: #f0f4ff;
        --text-muted: #8892a4;
        --pass: #00c896;
        --fail: #ef4444;
        --warn: #f59e0b;
        --accent: #0ea5e9;
    }

    .stApp { background: var(--bg-primary); font-family: 'Space Grotesk', sans-serif; }
    .stApp > header { background: transparent; }

    /* Main container */
    .main .block-container { padding: 24px 32px; max-width: 1400px; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: var(--bg-secondary);
        border-right: 1px solid var(--border);
    }

    /* Inputs */
    .stTextInput > div > div > input,
    .stTextInput > div > div > input:focus {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        color: var(--text-primary) !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }
    .stTextInput > div > div > input:focus { border-color: var(--accent) !important; }

    /* Buttons */
    .stButton > button {
        background: var(--accent) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 600 !important;
        padding: 8px 20px !important;
        transition: all 0.2s !important;
    }
    .stButton > button:hover { opacity: 0.88 !important; transform: translateY(-1px); }
    .stButton > button[kind="secondary"] { background: var(--bg-card) !important; border: 1px solid var(--border) !important; }

    /* File uploader */
    .stFileUploader > div {
        background: var(--bg-card) !important;
        border: 2px dashed var(--border) !important;
        border-radius: 12px !important;
        transition: border-color 0.2s !important;
    }
    .stFileUploader > div:hover { border-color: var(--accent) !important; }
    [data-testid="stFileUploadDropzone"] { background: transparent !important; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: var(--bg-secondary) !important;
        border-radius: 10px !important;
        padding: 4px !important;
        gap: 4px !important;
        border: 1px solid var(--border) !important;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent !important;
        color: var(--text-muted) !important;
        border-radius: 7px !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 600 !important;
        padding: 8px 20px !important;
    }
    .stTabs [aria-selected="true"] {
        background: var(--bg-card) !important;
        color: var(--text-primary) !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        color: var(--text-primary) !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }
    .streamlit-expanderContent { background: var(--bg-card) !important; border-radius: 0 0 8px 8px !important; }

    /* Alerts */
    .stAlert { border-radius: 8px !important; font-family: 'Space Grotesk', sans-serif !important; }

    /* Spinner */
    .stSpinner > div { border-top-color: var(--accent) !important; }

    /* Hide default Streamlit elements */
    #MainMenu, footer, .stDeployButton { visibility: hidden; }
    .viewerBadge_link__qRIco { display: none; }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: var(--bg-primary); }
    ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

    /* Image containers */
    .img-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 12px;
        text-align: center;
    }
    .img-card img { border-radius: 8px; }
    
    /* Stats row */
    .stat-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
        margin: 16px 0;
    }

    /* Report box */
    .report-box {
        background: #161b27;
        border: 1px solid #2d3548;
        border-radius: 12px;
        padding: 20px 24px;
        color: #c8d0e0;
        font-size: 14px;
        line-height: 1.7;
    }
</style>
""", unsafe_allow_html=True)


# ─── Init ─────────────────────────────────────────────────────────────────────
initialize_db()

if "user" not in st.session_state:
    st.session_state.user = None
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None


# ─── Header ───────────────────────────────────────────────────────────────────
def render_header():
    user = st.session_state.user
    col1, col2, col3 = st.columns([1, 3, 1])
    with col1:
        st.markdown("""
        <div style="display:flex; align-items:center; gap:10px; padding:8px 0;">
            <div style="
                width:40px; height:40px; border-radius:10px;
                background:linear-gradient(135deg, #0ea5e9, #6366f1);
                display:flex; align-items:center; justify-content:center;
                font-size:20px;
            ">🔬</div>
            <div>
                <div style="font-size:16px; font-weight:800; color:#f0f4ff; letter-spacing:-0.5px;">DefectVision AI</div>
                <div style="font-size:10px; color:#8892a4; letter-spacing:1px; text-transform:uppercase;">Industrial Inspection</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="text-align:center; padding:10px 0;">
            <span style="font-size:11px; color:#8892a4; letter-spacing:2px; text-transform:uppercase;">
                AI-Powered Quality Control System &nbsp;·&nbsp; MobileNetV2 &nbsp;·&nbsp; Grad-CAM
            </span>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        if user:
            st.markdown(f"""
            <div style="text-align:right; padding:8px 0;">
                <div style="font-size:13px; color:#f0f4ff; font-weight:600;">👤 {user['username']}</div>
                <div style="font-size:11px; color:#8892a4;">Logged In</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<hr style='border:none; border-top:1px solid #2d3548; margin:0 0 20px 0;'>", unsafe_allow_html=True)


# ─── Auth Page ────────────────────────────────────────────────────────────────
def render_auth():
    st.markdown("""
    <div style="max-width:440px; margin:60px auto 0 auto;">
        <div style="text-align:center; margin-bottom:36px;">
            <div style="font-size:56px; margin-bottom:12px;">🔬</div>
            <div style="font-size:28px; font-weight:800; color:#f0f4ff; letter-spacing:-1px;">DefectVision AI</div>
            <div style="font-size:14px; color:#8892a4; margin-top:6px;">Industrial Defect Detection Platform</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Center the auth form
    _, center, _ = st.columns([1, 2, 1])
    with center:
        tab_login, tab_signup = st.tabs(["🔐 Sign In", "📝 Create Account"])

        with tab_login:
            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
            username = st.text_input("Username", key="login_user", placeholder="Enter username")
            password = st.text_input("Password", type="password", key="login_pass", placeholder="Enter password")
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            if st.button("Sign In", use_container_width=True, key="btn_login"):
                if username and password:
                    result = login_user(username, password)
                    if result["success"]:
                        st.session_state.user = result
                        st.success("Welcome back!")
                        st.rerun()
                    else:
                        st.error(f"❌ {result['error']}")
                else:
                    st.warning("Please enter both username and password.")

        with tab_signup:
            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
            new_user = st.text_input("Username", key="reg_user", placeholder="Choose a username")
            new_pass = st.text_input("Password", type="password", key="reg_pass", placeholder="Choose a password")
            confirm = st.text_input("Confirm Password", type="password", key="reg_confirm", placeholder="Repeat password")
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            if st.button("Create Account", use_container_width=True, key="btn_register"):
                if not new_user or not new_pass:
                    st.warning("Please fill in all fields.")
                elif new_pass != confirm:
                    st.error("❌ Passwords do not match.")
                elif len(new_pass) < 4:
                    st.error("❌ Password must be at least 4 characters.")
                else:
                    result = register_user(new_user, new_pass)
                    if result["success"]:
                        st.session_state.user = result
                        st.success("Account created! Welcome!")
                        st.rerun()
                    else:
                        st.error(f"❌ {result['error']}")

    st.markdown("""
    <div style="text-align:center; margin-top:40px; color:#8892a4; font-size:12px;">
        DefectVision AI · Industrial Quality Control · v2.0
    </div>
    """, unsafe_allow_html=True)


# ─── Main Dashboard ───────────────────────────────────────────────────────────
def render_dashboard():
    user = st.session_state.user
    render_header()

    # Navigation
    tabs = st.tabs(["🔍 Inspect", "📊 Analysis", "📋 History", "⚙️ Settings"])

    # ── TAB 1: INSPECT ────────────────────────────────────────────────────────
    with tabs[0]:
        col_upload, col_results = st.columns([1, 1.5], gap="large")

        with col_upload:
            section_header("Upload Component Image", "📤")
            uploaded = st.file_uploader(
                "Drag & drop or click to upload",
                type=["jpg", "jpeg", "png", "bmp", "tiff"],
                label_visibility="collapsed",
                key="file_uploader"
            )

            if uploaded:
                image = Image.open(uploaded).convert("RGB")
                img_array = np.array(image)
                st.markdown('<div class="img-card">', unsafe_allow_html=True)
                st.image(image, caption=f"📁 {uploaded.name}", use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

                # Image info
                st.markdown(f"""
                <div style="display:flex; gap:16px; margin-top:12px; flex-wrap:wrap;">
                    <span style="font-size:12px; color:#8892a4;">
                        📐 {image.width} × {image.height}px
                    </span>
                    <span style="font-size:12px; color:#8892a4;">
                        📁 {uploaded.name}
                    </span>
                    <span style="font-size:12px; color:#8892a4;">
                        💾 {len(uploaded.getvalue()) // 1024} KB
                    </span>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

                if st.button("🚀 Run Defect Analysis", use_container_width=True, key="btn_analyze"):
                    with st.spinner("Running AI inspection..."):
                        # Lazy import heavy dependencies
                        from modules.model import predict, generate_gradcam, count_defect_regions, CLASSES
                        from modules.report import generate_report

                        # Convert RGB to BGR for OpenCV ops
                        import cv2
                        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

                        # Run prediction
                        result = predict(img_bgr)

                        # Grad-CAM
                        pred_idx = CLASSES.index(result["prediction"])
                        heatmap = generate_gradcam(img_bgr, pred_idx)

                        # Defect count
                        defect_count = count_defect_regions(img_array, result["prediction"])

                        # AI Report
                        report = generate_report(
                            result["prediction"], result["confidence"],
                            result["quality_score"], result["result"],
                            result["defect_info"], defect_count
                        )

                        # Save to DB
                        save_inspection(
                            user["user_id"],
                            uploaded.name,
                            result["prediction"],
                            result["confidence"],
                            result["quality_score"],
                            result["result"],
                            json.dumps([(c, round(v, 4)) for c, v in result["top3"]])
                        )

                        # Store in session
                        st.session_state.analysis_result = {
                            **result,
                            "heatmap": heatmap,
                            "defect_count": defect_count,
                            "report": report,
                            "image": img_array,
                            "filename": uploaded.name
                        }
                    st.rerun()

        with col_results:
            section_header("Inspection Results", "📋")

            if st.session_state.analysis_result:
                r = st.session_state.analysis_result

                # Main verdict
                result_badge(r["result"])

                # Key metrics row
                m1, m2, m3 = st.columns(3)
                with m1:
                    conf_color = "#00c896" if r["confidence"] >= 80 else "#f59e0b" if r["confidence"] >= 60 else "#ef4444"
                    metric_card("Confidence", f"{r['confidence']:.1f}%", "", conf_color)
                with m2:
                    metric_card("Detected Class", r["prediction"].capitalize(), "", "#6366f1")
                with m3:
                    dc = r["defect_count"]
                    metric_card("Defect Regions", str(dc["count"]), f"{dc['area_pct']}% surface area", "#0ea5e9")

                # Quality gauge
                quality_gauge(r["quality_score"])

                # Defect info card
                defect_info_card(r["defect_info"], r["prediction"])

            else:
                st.markdown("""
                <div style="
                    background:#1e2433; border:2px dashed #2d3548;
                    border-radius:14px; padding:60px 24px; text-align:center;
                ">
                    <div style="font-size:48px; margin-bottom:16px;">🔍</div>
                    <div style="font-size:16px; color:#f0f4ff; font-weight:600; margin-bottom:8px;">
                        No Inspection Results Yet
                    </div>
                    <div style="font-size:13px; color:#8892a4;">
                        Upload an image and click "Run Defect Analysis"<br>to begin automated inspection.
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # ── TAB 2: ANALYSIS ───────────────────────────────────────────────────────
    with tabs[1]:
        if not st.session_state.analysis_result:
            st.info("🔍 Run an inspection first to see detailed analysis.")
        else:
            r = st.session_state.analysis_result
            section_header("Visual Analysis", "🧠")

            img_col, heat_col = st.columns(2, gap="medium")
            with img_col:
                st.markdown('<div class="img-card">', unsafe_allow_html=True)
                st.image(r["image"], caption="Original Image", use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
            with heat_col:
                st.markdown('<div class="img-card">', unsafe_allow_html=True)
                st.image(r["heatmap"], caption="Grad-CAM Heatmap (Defect Regions)", use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            section_header("Prediction Analytics", "📊")
            chart1, chart2 = st.columns(2, gap="medium")
            with chart1:
                st.markdown("**Top 3 Predictions**")
                confidence_bars(r["top3"])
            with chart2:
                st.markdown("**Class Distribution**")
                prediction_pie(r["all_probs"])

            section_header("AI Inspection Report", "🤖")
            st.markdown("""
            <div style="font-size:11px; color:#8892a4; margin-bottom:12px;">
                Generated by AI language model · For informational purposes only
            </div>
            """, unsafe_allow_html=True)

            # Render report with sections
            report_text = r["report"]
            st.markdown(f'<div class="report-box">{report_text.replace(chr(10), "<br>")}</div>',
                        unsafe_allow_html=True)

            # Defect region summary
            dc = r["defect_count"]
            section_header("Defect Region Estimation", "🗺️")
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                metric_card("Detected Regions", str(dc["count"]), "image contour analysis", "#f59e0b")
            with col_b:
                metric_card("Surface Coverage", f"{dc['area_pct']}%", "of inspected area", "#ef4444" if dc["area_pct"] > 10 else "#00c896")
            with col_c:
                sev = r["defect_info"].get("severity", "None")
                sev_color = {"None": "#00c896", "Low–Medium": "#f59e0b", "Medium": "#f97316",
                             "High": "#ef4444", "Critical": "#dc2626"}.get(sev, "#0ea5e9")
                metric_card("Severity Level", sev, "", sev_color)

    # ── TAB 3: HISTORY ────────────────────────────────────────────────────────
    with tabs[2]:
        section_header("Inspection History", "📋")
        stats = get_user_stats(user["user_id"])

        s1, s2, s3, s4, s5 = st.columns(5)
        with s1:
            metric_card("Total Inspections", str(stats["total"]), "", "#0ea5e9")
        with s2:
            metric_card("Passed", str(stats["passes"]), "", "#00c896")
        with s3:
            metric_card("Failed", str(stats["fails"]), "", "#ef4444")
        with s4:
            metric_card("Pass Rate", f"{stats['pass_rate']}%", "", "#6366f1")
        with s5:
            metric_card("Avg Quality", f"{stats['avg_quality']}", "/100", "#f59e0b")

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        history = get_user_history(user["user_id"])
        history_table(history)

        if history:
            if st.button("🗑️ Clear My History", key="clear_history"):
                st.warning("⚠️ This feature would clear your history. (Disabled in demo mode)")

    # ── TAB 4: SETTINGS ───────────────────────────────────────────────────────
    with tabs[3]:
        section_header("Settings & Information", "⚙️")

        col_s1, col_s2 = st.columns(2, gap="large")

        with col_s1:
            st.markdown("""
            <div style="background:#1e2433; border:1px solid #2d3548; border-radius:12px; padding:20px;">
                <div style="font-size:15px; font-weight:700; color:#f0f4ff; margin-bottom:16px;">System Information</div>
                <table style="width:100%; color:#c8d0e0; font-size:13px; border-collapse:collapse;">
                    <tr><td style="padding:6px 0; color:#8892a4;">Model</td><td>MobileNetV2</td></tr>
                    <tr><td style="padding:6px 0; color:#8892a4;">Input Size</td><td>224 × 224 px</td></tr>
                    <tr><td style="padding:6px 0; color:#8892a4;">Classes</td><td>Normal, Scratches, Dents, Corrosion, Cracks</td></tr>
                    <tr><td style="padding:6px 0; color:#8892a4;">Explainability</td><td>Grad-CAM</td></tr>
                    <tr><td style="padding:6px 0; color:#8892a4;">Report Generator</td><td>Ollama LLaMA3 (fallback: template)</td></tr>
                    <tr><td style="padding:6px 0; color:#8892a4;">Database</td><td>SQLite</td></tr>
                    <tr><td style="padding:6px 0; color:#8892a4;">Version</td><td>2.0.0</td></tr>
                </table>
            </div>
            """, unsafe_allow_html=True)

        with col_s2:
            st.markdown("""
            <div style="background:#1e2433; border:1px solid #2d3548; border-radius:12px; padding:20px;">
                <div style="font-size:15px; font-weight:700; color:#f0f4ff; margin-bottom:16px;">Decision Thresholds</div>
                <table style="width:100%; color:#c8d0e0; font-size:13px; border-collapse:collapse;">
                    <tr>
                        <td style="padding:8px 0;">
                            <span style="background:#00c89622; color:#00c896; border:1px solid #00c89644; border-radius:4px; padding:2px 8px; font-size:11px; font-weight:600;">PASS</span>
                        </td>
                        <td style="padding:8px 0; color:#8892a4;">Normal class · Confidence ≥ 60%</td>
                    </tr>
                    <tr>
                        <td style="padding:8px 0;">
                            <span style="background:#ef444422; color:#ef4444; border:1px solid #ef444444; border-radius:4px; padding:2px 8px; font-size:11px; font-weight:600;">FAIL</span>
                        </td>
                        <td style="padding:8px 0; color:#8892a4;">Defect class · Confidence ≥ 60%</td>
                    </tr>
                    <tr>
                        <td style="padding:8px 0;">
                            <span style="background:#f59e0b22; color:#f59e0b; border:1px solid #f59e0b44; border-radius:4px; padding:2px 8px; font-size:11px; font-weight:600;">UNCERTAIN</span>
                        </td>
                        <td style="padding:8px 0; color:#8892a4;">Any class · Confidence < 60%</td>
                    </tr>
                </table>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

        with st.expander("🔌 Ollama LLM Configuration"):
            st.markdown("""
            **To enable AI-generated reports:**

            1. Install Ollama: `curl -fsSL https://ollama.com/install.sh | sh`
            2. Pull a model: `ollama pull llama3`
            3. Start the server: `ollama serve`
            4. The application will automatically detect Ollama at `http://localhost:11434`

            If Ollama is unavailable, a structured template report is used automatically.
            """)

        st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
        if st.button("🚪 Sign Out", key="btn_logout"):
            st.session_state.user = None
            st.session_state.analysis_result = None
            st.rerun()


# ─── Main Entry ───────────────────────────────────────────────────────────────
def main():
    if st.session_state.user is None:
        render_auth()
    else:
        render_dashboard()


if __name__ == "__main__":
    main()
