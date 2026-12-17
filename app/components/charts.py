import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def style(fig, height=270):
    fig.update_layout(height=height, margin=dict(l=12,r=12,t=24,b=12),
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      font=dict(color='#cbd5e1'), legend=dict(orientation='h', y=1.12),
                      xaxis=dict(gridcolor='#233449'), yaxis=dict(gridcolor='#233449'))
    return fig


def render_charts(snapshot, key='dash'):
    if not snapshot or not snapshot['points']:
        st.info('Grafik akan muncul setelah frame pertama berhasil diprediksi. Tidak ada data simulasi.')
        return
    df = pd.DataFrame(snapshot['points'])
    counts = snapshot['counts']
    left,right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown('**Komposisi slot · frame terakhir**')
            fig = go.Figure(go.Bar(x=['Kosong','Terisi'],y=[counts.empty,counts.occupied], marker_color=['#34d399','#fb7185'],text=[counts.empty,counts.occupied],textposition='auto'))
            fig.update_yaxes(rangemode='tozero', dtick=1 if counts.total < 10 else None)
            st.plotly_chart(style(fig),use_container_width=True,key=f'{key}_slots')
    with right:
        with st.container(border=True):
            st.markdown('**Mobil bergerak · per frame**')
            fig = go.Figure(go.Scatter(x=df.seconds,y=df.moving_car, mode='lines+markers',line=dict(color='#fbbf24'),marker=dict(size=3)))
            fig.update_xaxes(title='Waktu video (detik)'); fig.update_yaxes(rangemode='tozero')
            st.plotly_chart(style(fig),use_container_width=True,key=f'{key}_moving')
    with st.container(border=True):
        st.markdown('**Tren okupansi selama pemrosesan**')
        fig = go.Figure(go.Scatter(x=df.seconds,y=df.occupancy,mode='lines+markers', name='Okupansi aktual',line=dict(color='#38bdf8'),marker=dict(size=3)))
        if snapshot['settings'].smoothing > 1:
            fig.add_scatter(x=df.seconds,y=df.smoothed,mode='lines',name='Rata-rata bergerak',line=dict(color='#a78bfa',dash='dot'))
        fig.update_xaxes(title='Waktu video (detik)'); fig.update_yaxes(range=[0,100],ticksuffix='%')
        st.plotly_chart(style(fig,310),use_container_width=True,key=f'{key}_trend')
        st.caption(f'Menampilkan hingga 600 titik prediksi terakhir ({len(df)} titik saat ini). Rata-rata sesi tetap mencakup seluruh frame yang diprediksi.')
