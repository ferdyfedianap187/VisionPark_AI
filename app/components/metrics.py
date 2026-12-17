import streamlit as st
from src.parking_counter import parking_status


def render_metrics(snapshot):
    counts = snapshot['counts'] if snapshot and snapshot['processed'] else None
    cards = [('SLOT KOSONG','empty','#34d399','Tersedia'), ('SLOT TERISI','occupied','#fb7185','Digunakan'),
             ('MOBIL BERGERAK','moving_car','#fbbf24','Deteksi per frame'), ('TOTAL SLOT','total','#38bdf8','Kosong + terisi')]
    cols = st.columns(4)
    for col, (title,key,color,subtitle) in zip(cols,cards):
        value = getattr(counts,key) if counts is not None else '—'
        col.markdown(f'<div class="vp-kpi" style="--accent:{color}"><div class="vp-kpi-label">{title}</div><div class="vp-value">{value}</div><div class="vp-muted">{subtitle}</div></div>', unsafe_allow_html=True)
    rate = counts.occupancy if counts else 0.0
    availability = counts.availability if counts else 0.0
    left,right = st.columns([2,1])
    with left:
        with st.container(border=True):
            st.markdown('**Tingkat okupansi**')
            st.progress(rate/100, text=f'{rate:.1f}% okupansi · {availability:.1f}% ketersediaan')
    with right:
        with st.container(border=True):
            label,color = parking_status(rate) if counts and counts.total else ('Belum ada slot terdeteksi','#94a3b8')
            st.markdown('**Status area parkir**')
            st.markdown(f'<span style="color:{color}">● {label}</span>',unsafe_allow_html=True)
    if counts and not (counts.total or counts.moving_car):
        st.info('Tidak ada objek terdeteksi pada frame terakhir. Periksa video atau confidence threshold.')
    st.caption('Angka merupakan deteksi pada frame terakhir yang diprediksi, bukan kendaraan atau slot unik. Mobil bergerak tidak termasuk total slot.')
