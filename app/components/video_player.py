import streamlit as st
from src.utils import DEFAULT_VIDEO, MODEL_PATH, MAX_UPLOAD_MB, make_upload_file, remove_temp, duration_text
from src.video_processor import inspect_video, VideoJob
from app.components.dashboard import hero
from app.components.metrics import render_metrics
from app.components.charts import render_charts

ACTIVE = {'starting','running','stopping'}


def render_video(settings, detector_factory):
    hero('Deteksi Video','Pilih video MP4, atur parameter, dan mulai monitoring secara langsung.')

    @st.fragment(run_every=0.75)
    def panel():
        job = st.session_state.get('job')
        if job:
            job.touch()
        snap = job.snapshot() if job else None
        active = bool(snap and snap['status'] in ACTIVE)
        if st.session_state.get('reset_pending') and not active:
            st.session_state.job = None
            st.session_state.reset_pending = False
            job = snap = None
        source = st.radio('Sumber video',['Video bawaan','Upload MP4'],horizontal=True,key='video_source',disabled=active)
        upload = None
        if source == 'Upload MP4':
            upload = st.file_uploader(f'Video MP4 (maks. {MAX_UPLOAD_MB} MB)',type=['mp4'],key='video_upload',disabled=active)
        name = DEFAULT_VIDEO.name if source=='Video bawaan' else (upload.name if upload else None)
        try:
            token = ('default',DEFAULT_VIDEO.stat().st_mtime_ns) if source=='Video bawaan' else ('upload',getattr(upload,'file_id',None),upload.name,upload.size) if upload else None
            if token is not None and token != st.session_state.get('probe_token'):
                temp = None
                try:
                    path = DEFAULT_VIDEO if source=='Video bawaan' else make_upload_file(upload)
                    if source!='Video bawaan': temp = path
                    st.session_state.probe_info = inspect_video(path)
                    st.session_state.probe_error = ''
                except Exception as exc:
                    st.session_state.probe_info = None
                    st.session_state.probe_error = str(exc)
                finally:
                    remove_temp(temp)
                st.session_state.probe_token = token
            info = st.session_state.get('probe_info') if token is not None else None
            if token is not None and st.session_state.get('probe_error'):
                st.error(st.session_state.probe_error)
        except Exception as exc:
            info = None
            st.error(f'Video tidak tersedia: {exc}')
        if info:
            st.caption(f'VIDEO · {name}')
            for col,label,val in zip(st.columns(4),['Resolusi','FPS asli','Durasi','Total frame'],[f'{info.width} × {info.height}',f'{info.fps:.2f}',duration_text(info.duration),f'{info.frames:,}']):
                col.metric(label,val)
        elif not name:
            st.info('Unggah video untuk melanjutkan.')
        if not MODEL_PATH.is_file(): st.error('Model belum tersedia. Letakkan best.pt di folder models.')
        ready = bool(info and MODEL_PATH.is_file() and not active)
        cols = st.columns(4)
        start = cols[0].button('▶ Start Detection',type='primary',disabled=not ready,use_container_width=True)
        stop = cols[1].button('■ Stop Detection',disabled=not active or snap['status']=='stopping',use_container_width=True)
        reset = cols[2].button('↺ Reset',disabled=not bool(job),use_container_width=True)
        replay = cols[3].button('⟳ Replay Video',disabled=not ready or token != st.session_state.get('last_job_token'),use_container_width=True,help='Mengulang sumber yang sama dari frame pertama; sesi baru.')
        if stop and job:
            job.stop()
            st.rerun()
        if reset and job:
            if active:
                job.stop(); st.session_state.reset_pending = True
            else:
                st.session_state.job = None
            st.rerun()
        if start or replay:
            temp = None
            try:
                path = DEFAULT_VIDEO if source=='Video bawaan' else make_upload_file(upload)
                if source!='Video bawaan': temp = path
                job_settings = st.session_state.get('last_job_settings',settings) if replay else settings
                new_job = VideoJob(path,name,info,job_settings,detector_factory,temporary=bool(temp))
                new_job.start()
                st.session_state.job = new_job
                st.session_state.last_job_token = token
                st.session_state.last_job_settings = job_settings
                temp = None  # worker sekarang memiliki file sementara
            except Exception as exc:
                remove_temp(temp)
                st.error(f'Gagal memulai deteksi: {exc}')
            else:
                st.rerun()
        if not snap:
            st.markdown('<div class="vp-empty"><strong>VIDEO MONITOR</strong><p>Frame beranotasi akan ditampilkan di sini setelah Start Detection.</p></div>',unsafe_allow_html=True)
            render_metrics(None)
            return
        status = snap['status']
        labels = {'starting':'Memuat model lokal','running':'Deteksi berlangsung','stopping':'Menghentikan setelah inferensi aktif','stopped':'Deteksi dihentikan','completed':'Deteksi selesai','error':'Deteksi gagal'}
        if status=='completed': st.success(labels[status] + (' · riwayat disimpan' if not snap['warning'] else ''))
        elif status=='error': st.error(f"{labels[status]}: {snap['error']}")
        else: st.info(labels[status])
        if snap['warning']: st.warning(snap['warning'])
        st.caption(f"Sesi {snap['id'][:8]} · {snap['name']} · conf {snap['settings'].conf:.2f} · imgsz {snap['settings'].imgsz} · interval {snap['settings'].interval}")
        if snap['jpeg']:
            st.image(snap['jpeg'],use_container_width=True,caption=f"Frame prediksi #{snap['last_detection_frame']:,}")
        else:
            st.markdown('<div class="vp-empty">Belum ada frame hasil prediksi.</div>',unsafe_allow_html=True)
        progress = 1.0 if status=='completed' else min(1.0,snap['frame']/max(1,snap['total']))
        st.progress(progress,text=f'{progress:.1%} · frame sumber {snap["frame"]:,}/{snap["total"]:,}')
        for col,label,value in zip(st.columns(4),['Frame diprediksi','FPS pemrosesan','Waktu proses','Frame prediksi terakhir'],[f'{snap["processed"]:,}',f'{snap["fps"]:.2f}',duration_text(snap['elapsed']),f'{snap["last_detection_frame"]:,}']):
            col.metric(label,value)
        render_metrics(snap)
        render_charts(snap,'video')
    panel()
