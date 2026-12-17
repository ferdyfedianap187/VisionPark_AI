import streamlit as st
from app.components.metrics import render_metrics
from app.components.charts import render_charts
from src.utils import duration_text


def hero(title,subtitle):
    st.markdown(f'<div class="vp-hero"><div class="vp-eyebrow">VISIONPARK AI / INTELLIGENT PARKING</div><h1>{title}</h1><div class="vp-muted">{subtitle}</div></div>',unsafe_allow_html=True)


def latest_snapshot():
    job = st.session_state.get('job')
    if job is not None:
        job.touch()
        return job.snapshot()
    return None


def render_dashboard():
    hero('Parking Overview','Pantau kondisi area parkir berdasarkan prediksi YOLO pada video.')
    @st.fragment(run_every=1.0)
    def live():
        snap = latest_snapshot()
        if snap:
            st.caption(f"Sesi {snap['id'][:8]} · {snap['name']} · {snap['status'].upper()} · {duration_text(snap['elapsed'])}")
            if snap['error']: st.error(snap['error'])
            if snap['warning']: st.warning(snap['warning'])
        else:
            st.info('Belum ada sesi deteksi. Buka menu Deteksi Video untuk memulai.')
        render_metrics(snap)
        if snap and snap['jpeg']:
            with st.expander('Frame hasil prediksi terbaru',expanded=False):
                st.image(snap['jpeg'],use_container_width=True)
        st.subheader('Monitoring analytics')
        render_charts(snap,'dashboard')
    live()
