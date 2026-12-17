import streamlit as st
import cv2
import tempfile
import os
import time
from datetime import datetime
from ultralytics import YOLO

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="VisionPark AI | Command Center",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS: GLASSMORPHISM & MODERN SAAS UI ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Latar Belakang Utama Gelap Elegan */
    .stApp {
        background: radial-gradient(circle at top right, #111827, #090d16 60%);
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 96%;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.85);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }

    /* Top Navbar / Hero Banner */
    .hero-banner {
        background: linear-gradient(120deg, rgba(30, 41, 59, 0.75), rgba(15, 23, 42, 0.9));
        backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 16px;
        padding: 1.35rem 1.8rem;
        margin-bottom: 1.4rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 800;
        background: linear-gradient(90deg, #f8fafc, #93c5fd);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.88rem;
        margin-top: 0.25rem;
    }

    /* Badge Status Live */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.6px;
        text-transform: uppercase;
    }
    .badge-live {
        background: rgba(34, 197, 94, 0.15);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.4);
    }
    .badge-idle {
        background: rgba(148, 163, 184, 0.12);
        color: #cbd5e1;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    .pulse-dot {
        height: 8px;
        width: 8px;
        background-color: #4ade80;
        border-radius: 50%;
        box-shadow: 0 0 8px #4ade80;
        animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
        0% { transform: scale(0.95); opacity: 0.9; }
        50% { transform: scale(1.25); opacity: 0.4; }
        100% { transform: scale(0.95); opacity: 0.9; }
    }

    /* Kartu KPI Glassmorphism */
    .glass-kpi {
        background: rgba(30, 41, 59, 0.55);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        position: relative;
        overflow: hidden;
        transition: transform 0.2s ease;
    }
    .glass-kpi::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
    }
    .kpi-blue::before { background: linear-gradient(90deg, #3b82f6, #60a5fa); }
    .kpi-green::before { background: linear-gradient(90deg, #10b981, #34d399); }
    .kpi-red::before { background: linear-gradient(90deg, #ef4444, #f87171); }
    .kpi-amber::before { background: linear-gradient(90deg, #f59e0b, #fbbf24); }

    .kpi-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        color: #94a3b8;
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .kpi-number {
        font-size: 2.15rem;
        font-weight: 800;
        color: #f8fafc;
        margin-top: 0.4rem;
        line-height: 1;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 0.45rem;
    }

    /* Panel Kanan (Side Cards) */
    .side-card {
        background: rgba(30, 41, 59, 0.55);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 1.25rem;
        margin-bottom: 1rem;
    }
    .side-card-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 0.85rem;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Legenda Pill */
    .legend-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.55rem 0.75rem;
        background: rgba(15, 23, 42, 0.5);
        border-radius: 8px;
        margin-bottom: 0.5rem;
        border: 1px solid rgba(255, 255, 255, 0.04);
    }
    .legend-left {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 0.85rem;
        color: #e2e8f0;
        font-weight: 500;
    }
    .color-pill {
        width: 10px;
        height: 10px;
        border-radius: 50%;
    }
    .legend-tag {
        font-size: 0.72rem;
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD MODEL ---
@st.cache_resource
def load_model(model_path):
    return YOLO(model_path)

model = load_model("best.pt")

# --- SIDEBAR KONTROL ---
with st.sidebar:
    st.markdown("## 🚘 VisionPark AI")
    st.caption("v1.0 • YOLOv8 Object Detection")
    st.divider()

    st.markdown("**1. Sumber Feed CCTV**")
    pilihan_sumber = st.selectbox(
        "Pilih input media:",
        ("Video Default (Bawaan)", "Upload Video CCTV Baru", "Live Camera / RTSP Stream"),
        label_visibility="collapsed"
    )

    sumber_video = None
    nama_sumber_aktif = "Belum dipilih"

    if pilihan_sumber == "Video Default (Bawaan)":
        if os.path.exists("parking_1920_1080_loop.mp4"):
            sumber_video = "parking_1920_1080_loop.mp4"
            nama_sumber_aktif = "CCTV_Loop_01.mp4"
            st.success("📁 File bawaan siap digunakan")
        else:
            st.error("File `parking_1920_1080_loop.mp4` tidak ditemukan.")

    elif pilihan_sumber == "Upload Video CCTV Baru":
        uploaded_file = st.file_uploader("Unggah rekaman (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
        if uploaded_file is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_file.read())
            sumber_video = tfile.name
            nama_sumber_aktif = uploaded_file.name
            st.success(f"✅ {uploaded_file.name}")

    elif pilihan_sumber == "Live Camera / RTSP Stream":
        input_stream = st.text_input("Index Webcam (0) atau URL RTSP:", value="0")
        if input_stream:
            sumber_video = int(input_stream) if input_stream.isdigit() else input_stream
            nama_sumber_aktif = f"Live Stream ({input_stream})"

    st.divider()
    st.markdown("**2. Kalibrasi Model**")
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.35,
        step=0.05
    )

    tampilkan_label = st.toggle("Tampilkan Label Kelas di Video", value=False)
    tebal_garis = st.select_slider("Ketebalan Garis Kotak", options=[1, 2, 3], value=2)

    st.divider()
    col_btn1, col_btn2 = st.columns(2)
    mulai_deteksi = col_btn1.button("▶️ Mulai", type="primary", use_container_width=True)
    berhenti_deteksi = col_btn2.button("⏹️ Stop", use_container_width=True)

# --- TOP HERO BANNER ---
badge_html = (
    '<span class="status-badge badge-live"><span class="pulse-dot"></span> LIVE MONITORING</span>'
    if mulai_deteksi else
    '<span class="status-badge badge-idle">● STANDBY</span>'
)

st.markdown(f"""
<div class="hero-banner">
    <div>
        <h1 class="hero-title">Smart Parking AI Command Center</h1>
        <div class="hero-subtitle">Sumber Aktif: <b>{nama_sumber_aktif}</b> • Threshold: <b>{int(conf_threshold*100)}%</b></div>
    </div>
    <div>{badge_html}</div>
</div>
""", unsafe_allow_html=True)

# --- FUNGSI RENDER KPI CARDS ---
def render_kpi(placeholder, total, empty, occupied, moving, fps=0.0):
    with placeholder.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f"""
            <div class="glass-kpi kpi-blue">
                <div class="kpi-header"><span>Total Kapasitas</span><span>🅿️</span></div>
                <div class="kpi-number">{total}</div>
                <div class="kpi-sub">Kecepatan: {fps:.1f} FPS</div>
            </div>
        """, unsafe_allow_html=True)
        c2.markdown(f"""
            <div class="glass-kpi kpi-green">
                <div class="kpi-header"><span>Tersedia (Empty)</span><span>🟢</span></div>
                <div class="kpi-number" style="color:#4ade80;">{empty}</div>
                <div class="kpi-sub">Siap ditempati</div>
            </div>
        """, unsafe_allow_html=True)
        c3.markdown(f"""
            <div class="glass-kpi kpi-red">
                <div class="kpi-header"><span>Terisi (Occupied)</span><span>🔴</span></div>
                <div class="kpi-number" style="color:#f87171;">{occupied}</div>
                <div class="kpi-sub">Kendaraan terparkir</div>
            </div>
        """, unsafe_allow_html=True)
        c4.markdown(f"""
            <div class="glass-kpi kpi-amber">
                <div class="kpi-header"><span>Melintas (Moving)</span><span>🟡</span></div>
                <div class="kpi-number" style="color:#fbbf24;">{moving}</div>
                <div class="kpi-sub">Sirkulasi jalur</div>
            </div>
        """, unsafe_allow_html=True)

kpi_placeholder = st.empty()
render_kpi(kpi_placeholder, 0, 0, 0, 0, 0.0)

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# --- TABS NAVIGASI ---
tab_live, tab_analytics = st.tabs(["🎥 Pemantauan Langsung (CCTV)", "📈 Evaluasi & Performa Model"])

with tab_live:
    col_main, col_side = st.columns([2.7, 1])

    with col_main:
        video_box = st.empty()
        if not mulai_deteksi:
            video_box.markdown("""
            <div style="background: rgba(30, 41, 59, 0.4); border: 1px dashed rgba(148, 163, 184, 0.3); border-radius: 16px; padding: 5rem 2rem; text-align: center; color: #94a3b8;">
                <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📹</div>
                <h3 style="color: #f8fafc; margin-bottom: 0.3rem;">Siap Memulai Deteksi Real-Time</h3>
                <p style="font-size: 0.9rem; max-width: 460px; margin: 0 auto;">Pilih sumber video CCTV atau unggah rekaman baru melalui panel kontrol di sebelah kiri, lalu tekan tombol <b>▶️ Mulai</b>.</p>
            </div>
            """, unsafe_allow_html=True)

    with col_side:
        # Panel Okupansi dengan SVG Circular Gauge
        gauge_placeholder = st.empty()
        def render_gauge(placeholder, okupansi_pct):
            stroke_color = "#22c55e" if okupansi_pct < 60 else ("#f59e0b" if okupansi_pct < 85 else "#ef4444")
            status_label = "LENGANG" if okupansi_pct < 60 else ("PADAT" if okupansi_pct < 85 else "HAMPIR PENUH")
            circumference = 251.2
            offset = circumference - (min(okupansi_pct, 100) / 100) * circumference

            with placeholder.container():
                st.markdown(f"""
                <div class="side-card" style="text-align: center;">
                    <div class="side-card-title" style="justify-content: center;">📊 Tingkat Okupansi Lahan</div>
                    <svg width="130" height="130" viewBox="0 0 100 100" style="margin: 0.2rem auto;">
                        <circle cx="50" cy="50" r="40" stroke="rgba(148,163,184,0.15)" stroke-width="9" fill="none"/>
                        <circle cx="50" cy="50" r="40" stroke="{stroke_color}" stroke-width="9" fill="none"
                                stroke-dasharray="{circumference}" stroke-dashoffset="{offset}"
                                stroke-linecap="round" transform="rotate(-90 50 50)"/>
                        <text x="50" y="53" text-anchor="middle" fill="#f8fafc" font-size="18" font-weight="800">{okupansi_pct:.0f}%</text>
                    </svg>
                    <div style="margin-top: 0.4rem;">
                        <span style="background: rgba(255,255,255,0.07); color: {stroke_color}; padding: 4px 12px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.5px;">
                            {status_label}
                        </span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        render_gauge(gauge_placeholder, 0)

        # Panel Legenda Kelas
        st.markdown("""
        <div class="side-card">
            <div class="side-card-title">🏷️ Klasifikasi Objek</div>
            <div class="legend-row">
                <div class="legend-left"><span class="color-pill" style="background:#22c55e; box-shadow:0 0 6px #22c55e;"></span> Empty</div>
                <span class="legend-tag" style="background:rgba(34,197,94,0.15); color:#4ade80;">Kosong</span>
            </div>
            <div class="legend-row">
                <div class="legend-left"><span class="color-pill" style="background:#ef4444; box-shadow:0 0 6px #ef4444;"></span> Occupied</div>
                <span class="legend-tag" style="background:rgba(239,68,68,0.15); color:#f87171;">Terisi</span>
            </div>
            <div class="legend-row" style="margin-bottom:0;">
                <div class="legend-left"><span class="color-pill" style="background:#eab308; box-shadow:0 0 6px #eab308;"></span> Moving Car</div>
                <span class="legend-tag" style="background:rgba(234,179,8,0.15); color:#facc15;">Melintas</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

with tab_analytics:
    st.markdown("### Evaluasi Metrik Pelatihan YOLOv8")
    col_a1, col_a2 = st.columns(2)
    with col_a1:
        if os.path.exists("results.png"):
            st.image("results.png", caption="Kurva Training Loss & Validation Metrics (mAP50, Precision, Recall)", use_container_width=True)
        else:
            st.info("File `results.png` belum tersedia di folder proyek.")
    with col_a2:
        if os.path.exists("confusion_matrix.png"):
            st.image("confusion_matrix.png", caption="Confusion Matrix Prediksi Antar 3 Kelas", use_container_width=True)
        else:
            st.info("File `confusion_matrix.png` belum tersedia di folder proyek.")

# --- EKSEKUSI DETEKSI REAL-TIME ---
WARNA_KELAS = {
    "empty": (34, 197, 94),       # Hijau
    "occupied": (68, 68, 239),    # Merah
    "moving_car": (8, 179, 234)   # Kuning
}

if mulai_deteksi and sumber_video is not None:
    cap = cv2.VideoCapture(sumber_video)
    prev_time = time.time()

    while cap.isOpened() and not berhenti_deteksi:
        ret, frame = cap.read()
        if not ret:
            if isinstance(sumber_video, str) and not sumber_video.startswith("rtsp"):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                st.warning("Aliran video selesai atau koneksi terputus.")
                break

        frame = cv2.resize(frame, (1024, 600))
        results = model.predict(frame, conf=conf_threshold, verbose=False)

        hitungan = {"empty": 0, "occupied": 0, "moving_car": 0}

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            nama_kelas = model.names[cls_id]
            conf = float(box.conf[0])

            if nama_kelas in hitungan:
                hitungan[nama_kelas] += 1

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            warna = WARNA_KELAS.get(nama_kelas, (255, 255, 255))

            cv2.rectangle(frame, (x1, y1), (x2, y2), warna, tebal_garis)
            if tampilkan_label:
                label = f"{nama_kelas} {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, warna, 1)

        # Hitung FPS real-time
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0.0
        prev_time = curr_time

        total_slot = hitungan["empty"] + hitungan["occupied"]
        okupansi_pct = (hitungan["occupied"] / total_slot * 100) if total_slot > 0 else 0.0

        render_kpi(kpi_placeholder, total_slot, hitungan["empty"], hitungan["occupied"], hitungan["moving_car"], fps)
        render_gauge(gauge_placeholder, okupansi_pct)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        video_box.image(frame_rgb, channels="RGB", use_container_width=True)

    cap.release()
elif mulai_deteksi and sumber_video is None:
    st.warning("Pilih atau unggah sumber video terlebih dahulu pada panel di sebelah kiri.")