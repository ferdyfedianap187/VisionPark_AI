import streamlit as st
from app.components.dashboard import hero
from src.utils import IMAGES, MODEL_PATH
from src.parking_counter import EXPECTED_NAMES


def render_evaluation(detector_factory):
    hero('Evaluasi Model','Dokumentasi training dan informasi checkpoint asli.')
    st.markdown('### Informasi model')
    a,b,c = st.columns(3)
    a.metric('Algoritma','YOLO'); b.metric('Checkpoint','best.pt'); c.metric('Kelas diharapkan',3)
    st.write('Pemetaan yang diwajibkan:', EXPECTED_NAMES)
    if st.button('Verifikasi metadata model YOLO'):
        try:
            with st.spinner('Memuat checkpoint lokal...'):
                detector = detector_factory()
            st.session_state.verified_names = detector.names
            st.session_state.model_error = ''
        except Exception as exc:
            st.session_state.verified_names = None
            st.session_state.model_error = str(exc)
    if st.session_state.get('verified_names'):
        st.success('Metadata model cocok dengan pemetaan yang diwajibkan.')
        st.json(st.session_state.verified_names)
    elif st.session_state.get('model_error'):
        st.error(st.session_state.model_error)
    elif not MODEL_PATH.exists(): st.error('Checkpoint tidak ditemukan.')
    else: st.caption('Tekan verifikasi untuk membaca nama kelas langsung dari Ultralytics.')
    st.markdown('### Dokumentasi hasil training')
    for filename,title,description in [('results.png','Kurva hasil training','Amati perubahan loss dan metrik validasi terhadap epoch; periksa kestabilan serta indikasi overfitting.'),('confusion_matrix.png','Confusion matrix','Bandingkan prediksi yang benar di diagonal dengan kesalahan antar kelas di luar diagonal; perhatikan label sumbu serta normalisasi pada gambar.')]:
        with st.container(border=True):
            st.markdown(f'**{title}**')
            path = IMAGES/filename
            if path.is_file():
                try: st.image(str(path),use_container_width=True)
                except Exception as exc: st.error(f'Gambar gagal dibaca: {exc}')
            else:
                st.warning(f'{filename} belum tersedia. Tambahkan gambar evaluasi asli ke assets/images/. Tidak ada gambar atau nilai pengganti yang dibuat.')
            st.caption(description)
    st.markdown('### Cara membaca metrik')
    st.markdown('''**Precision:** proporsi deteksi positif yang benar, TP/(TP+FP).  
**Recall:** proporsi objek sebenarnya yang berhasil ditemukan, TP/(TP+FN).  
**mAP50:** rata-rata average precision antar kelas pada ambang IoU 0,50.  
**mAP50–95:** rata-rata AP pada ambang IoU 0,50 hingga 0,95 (interval 0,05), lebih ketat terhadap kualitas lokasi bounding box.  
**Confusion matrix:** menunjukkan hubungan kelas sebenarnya dan kelas prediksi, termasuk kesalahan antar kelas sesuai label sumbu.''')
    st.info('Nilai numerik tidak disalin atau ditebak dari gambar. Video bawaan merupakan video pengujian/demo, bukan dataset training. Evaluasi kuantitatif baru membutuhkan data beranotasi.')


def render_about():
    hero('Tentang VisionPark AI','Sistem deteksi dan monitoring ketersediaan parkir menggunakan Computer Vision secara real-time pada video.')
    st.write('VisionPark AI merupakan aplikasi Computer Vision untuk mendeteksi dan memantau kondisi area parkir melalui pemrosesan video menggunakan algoritma YOLO. Aplikasi berjalan lokal pada laptop dengan CPU.')
    st.markdown('### Tujuan')
    st.markdown('''- Mendeteksi kondisi slot parkir (kosong atau terisi).
- Mengidentifikasi deteksi mobil yang bergerak sesuai kelas model.
- Menghitung ketersediaan dan tingkat penggunaan slot parkir.
- Menampilkan statistik, grafik, dan riwayat monitoring secara visual.''')
    st.markdown('### Alur kerja')
    for col,n,t in zip(st.columns(4),['01','02','03','04'],['Input MP4','Inferensi YOLO','Hitung per frame','Visualisasi & CSV']):
        col.markdown(f'<div class="vp-kpi" style="--accent:#38bdf8"><div class="vp-kpi-label">STEP {n}</div><strong>{t}</strong></div>',unsafe_allow_html=True)
    st.markdown('### Teknologi')
    st.write('Python 3.11 · Streamlit · Ultralytics YOLO · OpenCV · NumPy · Pandas · Plotly · CSV')
    st.markdown('### Batasan dan pengembangan')
    st.write('Prediksi bukan identitas unik. Model dapat menghasilkan false positive, false negative atau kotak tumpang tindih. Belum ada tracking, ROI slot tetap, kamera langsung, atau jaminan real-time setara FPS asli. Kecepatan bergantung CPU, resolusi, dan interval frame.')
    st.caption('VisionPark AI v1.0 · Proyek Computer Vision · Pemrosesan video lokal')
