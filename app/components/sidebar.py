import streamlit as st
from src.utils import IMAGES, MODEL_PATH
from src.video_processor import Settings

PAGES = ['Dashboard','Deteksi Video','Riwayat Monitoring','Evaluasi Model','Tentang Aplikasi']


def render_sidebar():
    with st.sidebar:
        if (IMAGES/'logo.png').exists():
            st.image(str(IMAGES/'logo.png'),width=62)
        st.markdown('## VisionPark AI')
        st.caption('COMPUTER VISION  /  VIDEO MONITORING')
        page = st.radio('Navigasi',PAGES,key='navigation')
        st.divider()
        st.markdown('**Pengaturan inferensi**')
        conf = st.slider('Confidence threshold',0.05,0.95,0.45,0.05)
        imgsz = st.select_slider('Ukuran inference (px)',options=[320,416,512,640,768,960],value=640)
        interval = st.select_slider('Interval frame',options=[1,2,3,5,10,15,30],value=3,help='1 = setiap frame; 3 = frame 1, 4, 7, dan seterusnya.')
        smoothing = st.selectbox('Smoothing grafik', [1,3,5,10,20],index=2,format_func=lambda n: 'Nonaktif' if n==1 else f'{n} prediksi')
        st.caption('Pengaturan berlaku pada sesi berikutnya. CPU mode · MP4 only.')
        if MODEL_PATH.is_file():
            st.success('Checkpoint lokal tersedia')
        else:
            st.error('models/best.pt tidak ditemukan')
        st.caption('VisionPark AI · v1.0')
    return page, Settings(conf,imgsz,interval,smoothing)
