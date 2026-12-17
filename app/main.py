from pathlib import Path
import sys
# Mendukung python run.py maupun streamlit run app/app.py dari root proyek.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
import streamlit as st
from src.detector import DetectorResource
from src.utils import MODEL_PATH
from app.components.sidebar import render_sidebar
from app.components.dashboard import render_dashboard
from app.components.video_player import render_video
from app.components.history_page import render_history
from app.components.info_pages import render_evaluation, render_about

st.set_page_config(page_title='VisionPark AI | Parking Intelligence',page_icon='🅿️',layout='wide',initial_sidebar_state='expanded')
css = ROOT/'assets'/'styles'/'custom.css'
if css.exists():
    st.markdown(f'<style>{css.read_text(encoding="utf-8")}</style>',unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_detector_resource(path, modified_ns):
    # Resource yang sama dipakai antar rerun. Pemuatan YOLO dilakukan lazy,
    # sehingga thread worker tidak perlu memanggil API Streamlit.
    return DetectorResource(path)


try:
    resource = get_detector_resource(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    detector_factory = resource.get
except OSError:
    def detector_factory():
        raise FileNotFoundError('models/best.pt tidak ditemukan.')


page, settings = render_sidebar()
if page=='Dashboard':
    render_dashboard()
elif page=='Deteksi Video':
    render_video(settings,detector_factory)
else:
    @st.fragment(run_every=2.0)
    def keep_worker_alive():
        job = st.session_state.get('job')
        if job:
            job.touch()
            snap = job.snapshot()
            if snap['status'] in ('starting','running','stopping'):
                st.info('Deteksi masih berjalan. Buka Deteksi Video untuk melihat hasil atau menghentikan proses.')
                if st.button('Stop sesi aktif',key='global_stop'):
                    job.stop()
    keep_worker_alive()
    if page=='Riwayat Monitoring': render_history()
    elif page=='Evaluasi Model': render_evaluation(detector_factory)
    else: render_about()
