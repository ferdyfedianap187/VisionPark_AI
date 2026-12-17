import pandas as pd
import streamlit as st
from app.components.dashboard import hero
from src.history_manager import HistoryManager


def render_history():
    hero('Riwayat Monitoring','Arsip sesi deteksi yang selesai dan tersimpan di perangkat lokal.')
    manager = HistoryManager()
    try:
        rows = manager.read()
    except Exception as exc:
        st.error(f'Riwayat tidak dapat dibaca: {exc}')
        return
    if not rows:
        st.info('Belum ada riwayat. Selesaikan satu sesi deteksi terlebih dahulu.')
        return
    df = pd.DataFrame(rows)
    for col in ['frames_processed','avg_empty','avg_occupied','avg_moving_car','avg_occupancy','duration_seconds']:
        df[col] = pd.to_numeric(df[col],errors='coerce')
    df = df.sort_values('start_time',ascending=False)
    a,b = st.columns(2)
    date = a.selectbox('Filter tanggal',['Semua tanggal']+sorted(df.date.unique(),reverse=True))
    query = b.text_input('Cari nama video')
    filtered = df if date=='Semua tanggal' else df[df.date==date]
    if query: filtered = filtered[filtered.video_name.str.contains(query,case=False,regex=False,na=False)]
    st.metric('Jumlah sesi sesuai filter',len(filtered))
    if filtered.empty:
        st.info('Tidak ada sesi yang cocok dengan filter.')
        return
    st.dataframe(filtered,use_container_width=True,hide_index=True,column_config={
        'session_id':'ID sesi','date':'Tanggal','start_time':'Waktu mulai','video_name':'Nama video',
        'frames_processed':'Frame diprediksi','avg_empty':st.column_config.NumberColumn('Rerata kosong',format='%.2f'),
        'avg_occupied':st.column_config.NumberColumn('Rerata terisi',format='%.2f'),
        'avg_moving_car':st.column_config.NumberColumn('Rerata mobil bergerak',format='%.2f'),
        'avg_occupancy':st.column_config.NumberColumn('Rerata okupansi (%)',format='%.2f'),
        'duration_seconds':st.column_config.NumberColumn('Durasi proses (detik)',format='%.2f')})
    st.download_button('↓ Ekspor CSV sesuai filter',filtered.to_csv(index=False).encode('utf-8-sig'),'visionpark_history.csv','text/csv')
    indexed = filtered.set_index('session_id')
    selected = st.selectbox('Pilih detail sesi',list(indexed.index),format_func=lambda x: f"{indexed.loc[x,'video_name']} · {indexed.loc[x,'start_time']} · {x[:8]}")
    row = indexed.loc[selected]
    with st.container(border=True):
        st.markdown('**Ringkasan sesi**')
        st.write(f"{row.video_name} · {row.start_time} · {row.frames_processed:.0f} prediksi")
        for col,label,val in zip(st.columns(4),['Rerata kosong','Rerata terisi','Rerata mobil bergerak','Rerata okupansi'],[row.avg_empty,row.avg_occupied,row.avg_moving_car,row.avg_occupancy]):
            col.metric(label,f'{val:.2f}'+('%' if label=='Rerata okupansi' else ''))
        st.caption(f'Durasi proses: {row.duration_seconds:.2f} detik. Rata-rata dihitung dari semua frame yang diprediksi.')
    with st.expander('Hapus riwayat'):
        ids = st.multiselect('Pilih sesi yang akan dihapus',list(indexed.index),format_func=lambda x: f"{indexed.loc[x,'video_name']} · {x[:8]}")
        confirmed = st.checkbox('Saya mengonfirmasi penghapusan sesi yang dipilih.',key=f'history_confirm_{"_".join(ids)}')
        if st.button('Hapus sesi terpilih',disabled=not ids or not confirmed):
            try:
                manager.delete(set(ids))
                st.rerun()
            except Exception as exc:
                st.error(f'Gagal menghapus riwayat: {exc}')
