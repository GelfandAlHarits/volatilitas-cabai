"""
app.py
====================================================================
Aplikasi Streamlit — Dashboard Volatilitas Harga Cabai Indonesia.

Seluruh logika pemrosesan data & model (load data, GARCH, K-Means,
pipeline dataset baru) sudah dipindah ke `pipeline.py`. File ini
HANYA berisi hal-hal yang terkait UI:
  - Konfigurasi halaman & styling (CSS)
  - Wrapper caching (st.cache_data) di sekitar fungsi pipeline
  - Komponen halaman (page_*), sidebar, dan routing (main)

Jalankan dengan: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import warnings

from pipeline import (
    CAT_ORDER,
    load_and_preprocess,
    compute_garch,
    compute_clustering,
    cluster_dataset_baru,
)

warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Volatilitas Harga Cabai Indonesia",
    page_icon="🌶️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');
@import url('https://fonts.googleapis.com/icon?family=Material+Icons');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200&display=block');

.material-symbols-rounded, [class*="Icon"] {
    font-variation-settings: 'FILL' 0, 'wght' 400, 'GRAD' 0, 'opsz' 24;
    font-feature-settings: 'liga';
    -webkit-font-feature-settings: 'liga';
}

html, body { font-family: 'Poppins', sans-serif !important; }

p, h1, h2, h3, h4, h5, h6, label,
input, textarea, select, td, th, li, a,
[data-testid="stMarkdownContainer"], [data-testid="stText"],
[class*="stRadio"], [class*="stSelectbox"], [class*="stMultiSelect"],
[class*="stDataFrame"], [class*="stMetric"], [class*="stTabs"], [class*="stAlert"] {
    font-family: 'Poppins', sans-serif !important;
}
span:not(.material-icons):not(.material-symbols-rounded):not(.material-symbols-outlined) {
    font-family: 'Poppins', sans-serif !important;
}
div:not([class*="Icon"]):not([data-testid="collapsedControl"]) {
    font-family: 'Poppins', sans-serif !important;
}
.material-icons, .material-symbols-rounded, .material-symbols-outlined,
[class*="Icon"], [data-testid="collapsedControl"], [data-testid="collapsedControl"] *,
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapseButton"] *,
button span:only-child, [aria-label="Collapse sidebar"] *, [aria-label="Expand sidebar"] * {
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
}

.stApp { background-color: #f0f2f6 !important; color: #1a1a2e !important; }
.main .block-container { background-color: #f0f2f6 !important; padding-top: 1.5rem !important; max-width: 1300px !important; }

[data-testid="stSidebar"] {
    background-color: #ffffff !important;
    border-right: 3px solid #e53e3e !important;
    box-shadow: 2px 0 12px rgba(0,0,0,0.08) !important;
}
[data-testid="stSidebar"] * { color: #1a1a2e !important; }
[data-testid="stSidebar"] hr { border-color: #e2e8f0 !important; }

.stRadio > div { gap: 5px !important; }
.stRadio label {
    background: #f7fafc !important; border: 1.5px solid #e2e8f0 !important;
    border-radius: 10px !important; padding: 10px 14px !important;
    color: #4a5568 !important; font-weight: 500 !important; font-size: 14px !important;
    transition: all 0.2s ease !important; cursor: pointer !important;
}
.stRadio label:hover {
    background: #fff5f5 !important; border-color: #fc8181 !important;
    color: #c53030 !important; transform: translateX(3px) !important;
}
.stRadio label:has(input:checked) {
    background: #fff5f5 !important; border-color: #e53e3e !important;
    color: #c53030 !important; font-weight: 600 !important;
}

[data-testid="metric-container"] {
    background: #ffffff !important; border: 1.5px solid #e2e8f0 !important;
    border-top: 4px solid #e53e3e !important; border-radius: 14px !important;
    padding: 20px 16px !important; box-shadow: 0 2px 8px rgba(0,0,0,0.06) !important;
    transition: all 0.25s ease !important;
}
[data-testid="metric-container"]:hover {
    box-shadow: 0 6px 20px rgba(229,62,62,0.12) !important;
    transform: translateY(-3px) !important; border-top-color: #c53030 !important;
}
[data-testid="metric-container"] label {
    color: #718096 !important; font-size: 12px !important;
    font-weight: 600 !important; text-transform: uppercase !important; letter-spacing: 0.5px !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #1a1a2e !important; font-weight: 700 !important; font-size: 26px !important;
}

[data-testid="stDataFrame"] {
    border: 1.5px solid #e2e8f0 !important; border-radius: 12px !important;
    overflow: hidden !important; box-shadow: 0 1px 4px rgba(0,0,0,0.05) !important;
    background: #ffffff !important;
}

.stSelectbox > div > div, .stMultiSelect > div > div {
    background: #ffffff !important; border: 1.5px solid #cbd5e0 !important;
    border-radius: 10px !important; color: #2d3748 !important; font-size: 14px !important;
}
.stSelectbox > div > div:focus-within, .stMultiSelect > div > div:focus-within {
    border-color: #e53e3e !important; box-shadow: 0 0 0 3px rgba(229,62,62,0.1) !important;
}
.stSlider > div > div > div > div { background: #e53e3e !important; }

h1 {
    color: #c53030 !important; font-weight: 800 !important; font-size: 2rem !important;
    letter-spacing: -0.5px !important; -webkit-text-fill-color: #c53030 !important; background: none !important;
}
h2 { color: #2d3748 !important; font-weight: 700 !important; }
h3 { color: #4a5568 !important; font-weight: 600 !important; }
p, li { color: #2d3748 !important; line-height: 1.7 !important; }

.stAlert { border-radius: 10px !important; }
[data-baseweb="notification"] { border-radius: 10px !important; font-size: 14px !important; }
hr { border-color: #e2e8f0 !important; margin: 12px 0 !important; }

.stTabs [data-baseweb="tab-list"] {
    background: #ffffff !important; border-radius: 10px !important; padding: 4px !important;
    border: 1.5px solid #e2e8f0 !important; box-shadow: 0 1px 4px rgba(0,0,0,0.04) !important; gap: 4px !important;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important; color: #718096 !important;
    font-weight: 500 !important; font-size: 14px !important; padding: 8px 18px !important;
}
.stTabs [aria-selected="true"] {
    background: #e53e3e !important; color: #ffffff !important; font-weight: 600 !important;
}

.streamlit-expanderHeader {
    background: #ffffff !important; border: 1.5px solid #e2e8f0 !important;
    border-radius: 10px !important; color: #2d3748 !important;
    font-weight: 600 !important; font-size: 14px !important;
}
.streamlit-expanderContent {
    background: #f7fafc !important; border: 1.5px solid #e2e8f0 !important;
    border-top: none !important; border-radius: 0 0 10px 10px !important;
}

.stSpinner > div { border-top-color: #e53e3e !important; }
.stCaption { color: #718096 !important; font-size: 12px !important; }
.stProgress > div > div { background: #e53e3e !important; }
[data-baseweb="tag"] {
    background-color: #fff5f5 !important; border: 1px solid #fc8181 !important; color: #c53030 !important;
}

.badge { color: white; padding: 3px 12px; border-radius: 20px; font-size: 12px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


CLUSTER_COLORS = {
    'Sangat Tinggi': '#c53030',
    'Tinggi':        '#c05621',
    'Sedang':        '#b7791f',
    'Rendah':        '#276749',
    'Sangat Rendah': '#2b6cb0',
}


# ── Wrapper Caching di Sekitar Fungsi Pipeline ──
# st.cache_data sengaja diletakkan di sini (bukan di pipeline.py) supaya
# pipeline.py tetap murni & tidak bergantung pada Streamlit.

@st.cache_data(show_spinner=False)
def _load_and_preprocess_cached():
    return load_and_preprocess()


@st.cache_data(show_spinner=False)
def _compute_garch_cached(df):
    return compute_garch(df)


@st.cache_data(show_spinner=False)
def _compute_clustering_cached(df_vol):
    return compute_clustering(df_vol)

# ── Plotly Layout Helper ──

def chart_layout(fig, title="", height=450):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color='#1a1a2e', family='Poppins'), x=0.01),
        paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#ffffff',
        font=dict(color='#4a5568', family='Poppins', size=12),
        height=height, margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(bgcolor='rgba(255,255,255,0.95)', bordercolor='#e2e8f0', borderwidth=1,
                    font=dict(color='#2d3748', size=12)),
        xaxis=dict(gridcolor='#f0f2f6', linecolor='#cbd5e0',
                   tickfont=dict(color='#4a5568'), title_font=dict(color='#2d3748')),
        yaxis=dict(gridcolor='#f0f2f6', linecolor='#cbd5e0',
                   tickfont=dict(color='#4a5568'), title_font=dict(color='#2d3748')),
    )
    return fig


# ── Page: Dashboard ──

def page_dashboard(df, df_vol, df_clustered):
    import plotly.graph_objects as go

    st.markdown("# 🏠 Dashboard")
    st.markdown("### Gambaran Umum Penelitian Volatilitas Harga Cabai Indonesia")
    st.markdown("---")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🌏 Total Provinsi", df['provinsi'].nunique())
    c2.metric("🌶️ Komoditas", df['name'].nunique())
    c3.metric("📅 Rentang Data", f"{(df['Tanggal'].max() - df['Tanggal'].min()).days} hari")
    c4.metric("📊 Total Observasi", f"{len(df):,}")
    c5.metric("🎯 Best Silhouette", "0.6498")

    st.markdown("---")
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("#### 🔴 Top 15 Provinsi — Volatilitas Tertinggi")
        top15 = df_vol.head(15).copy()
        top15['warna'] = top15['Nilai_Volatilitas'].apply(
            lambda v: '#e53e3e' if v > top15['Nilai_Volatilitas'].quantile(0.75)
            else '#ed8936' if v > top15['Nilai_Volatilitas'].median() else '#48bb78'
        )
        fig = go.Figure(go.Bar(
            y=top15['Provinsi'], x=top15['Nilai_Volatilitas'], orientation='h',
            marker_color=top15['warna'],
            text=top15['Nilai_Volatilitas'].apply(lambda v: f'{v:.4f}'),
            textposition='outside', textfont=dict(color='#2d3748', size=11),
        ))
        chart_layout(fig, height=480)
        fig.update_layout(yaxis=dict(autorange='reversed', categoryorder='total ascending'))
        fig.update_xaxes(title_text='Mean Conditional Volatility')
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("#### 🥧 Distribusi Kategori Klaster")
        kat_count = df_clustered['Kategori'].value_counts().reset_index()
        kat_count.columns = ['Kategori', 'Jumlah']
        fig2 = go.Figure(go.Pie(
            labels=kat_count['Kategori'], values=kat_count['Jumlah'], hole=0.55,
            marker_colors=[CLUSTER_COLORS.get(k, '#aaa') for k in kat_count['Kategori']],
            textinfo='label+percent', textfont=dict(size=13),
        ))
        chart_layout(fig2, height=300)
        fig2.update_layout(margin=dict(t=20, b=10, l=10, r=10))
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown("#### 📋 Statistik Volatilitas")
        stats = df_vol['Nilai_Volatilitas'].describe().rename({
            'count': 'Jumlah', 'mean': 'Rata-rata', 'std': 'Std Dev',
            'min': 'Minimum', '25%': 'Q1', '50%': 'Median', '75%': 'Q3', 'max': 'Maksimum'
        })
        st.dataframe(pd.DataFrame({'Statistik': stats.index, 'Nilai': stats.values.round(4)}),
                     hide_index=True, use_container_width=True)

    st.markdown("---")
    st.info("📌 **Tentang Penelitian** — Memodelkan volatilitas harga cabai di 34 provinsi Indonesia "
            "menggunakan **GARCH(1,1)** + **K-Means Clustering** (K=5). "
            "Hasil: **Silhouette Score = 0.6498 | DBI = 0.427**.")


# ── Page: Analisis Data ──

def page_analisis_data(df):
    import plotly.express as px
    import plotly.graph_objects as go

    st.markdown("# 📊 Analisis Data")
    st.markdown("### Eksplorasi Data Harga Cabai 34 Provinsi")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["📈 Time Series Harga", "📉 Distribusi Return", "🗃️ Tabel Data"])

    with tab1:
        c1, c2 = st.columns(2)
        prov_sel = c1.selectbox("Pilih Provinsi", sorted(df['provinsi'].unique()), key='ts_prov')
        kom_sel  = c2.selectbox("Pilih Komoditas", df[df['provinsi'] == prov_sel]['name'].unique(), key='ts_komod')
        df_ts = df[(df['provinsi'] == prov_sel) & (df['name'] == kom_sel)].copy()

        fig = go.Figure(go.Scatter(
            x=df_ts['Tanggal'], y=df_ts['Harga'], name='Harga (Rp)',
            line=dict(color='#3182ce', width=2), fill='tozeroy', fillcolor='rgba(49,130,206,0.08)',
        ))
        chart_layout(fig, title=f"Harga {kom_sel} — {prov_sel}", height=400)
        fig.update_yaxes(title_text='Harga (Rp)', tickformat=',')
        fig.update_xaxes(title_text='Tanggal')
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Return Harian (%)")
        fig2 = go.Figure(go.Bar(
            x=df_ts['Tanggal'], y=df_ts['Return_100'], name='Return (%)',
            marker_color=df_ts['Return_100'].apply(lambda v: '#276749' if v >= 0 else '#c53030'),
        ))
        chart_layout(fig2, height=280)
        fig2.update_yaxes(title_text='Return (%)')
        st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        st.markdown("#### Distribusi Return Harian per Komoditas")
        komoditas_all = df['name'].unique()
        kor_sel = st.multiselect("Pilih Komoditas", komoditas_all, default=list(komoditas_all[:2]), key='dist_komod')
        palette = ['#3182ce', '#c53030', '#d69e2e', '#276749', '#a78bfa']
        fig3 = go.Figure()
        for i, k in enumerate(kor_sel):
            fig3.add_trace(go.Histogram(
                x=df[df['name'] == k]['Return_100'].dropna(), name=k,
                opacity=0.75, nbinsx=80, marker_color=palette[i % len(palette)],
            ))
        chart_layout(fig3, title='Distribusi Return Harian (%)', height=400)
        fig3.update_layout(barmode='overlay')
        fig3.update_xaxes(title_text='Return (%)')
        st.plotly_chart(fig3, use_container_width=True)

        st.markdown("#### Box Plot Distribusi Return per Provinsi")
        prov_multi = st.multiselect("Pilih Provinsi", sorted(df['provinsi'].unique()),
                                    default=sorted(df['provinsi'].unique())[:8], key='box_prov')
        fig4 = px.box(df[df['provinsi'].isin(prov_multi)], x='provinsi', y='Return_100', color='name',
                      color_discrete_sequence=['#3182ce', '#c53030'])
        chart_layout(fig4, title='Distribusi Return per Provinsi', height=420)
        fig4.update_xaxes(title_text='Provinsi', tickangle=-35)
        fig4.update_yaxes(title_text='Return (%)')
        st.plotly_chart(fig4, use_container_width=True)

    with tab3:
        st.markdown("#### Preview Data Bersih")
        n_show = st.slider("Jumlah baris", 10, 100, 20, step=10)
        prov_f = st.selectbox("Filter Provinsi", ['Semua'] + sorted(df['provinsi'].unique()), key='tab_prov')
        df_view = df if prov_f == 'Semua' else df[df['provinsi'] == prov_f]
        st.dataframe(
            df_view[['Tanggal', 'provinsi', 'name', 'Harga', 'Return', 'Return_100']].head(n_show)
            .rename(columns={'provinsi': 'Provinsi', 'name': 'Komoditas',
                             'Return': 'Return (fraksi)', 'Return_100': 'Return (%)'}),
            use_container_width=True, hide_index=True
        )
        st.caption(f"Total observasi: **{len(df):,}** baris")


# ── Page: GARCH Volatilitas ──

def page_garch(df, df_vol, df_param):
    import plotly.graph_objects as go
    from arch import arch_model

    st.markdown("# 📈 GARCH Volatilitas")
    st.markdown("### Pemodelan Volatilitas dengan GARCH(1,1)")
    st.markdown("---")
    st.info("**GARCH(1,1)** — *Generalized Autoregressive Conditional Heteroskedasticity* "
            "memodelkan bagaimana volatilitas harga berubah seiring waktu.")

    tab1, tab2, tab3 = st.tabs(["📊 Conditional Volatility", "📋 Parameter GARCH", "🏆 Ranking Provinsi"])

    with tab1:
        c1, c2 = st.columns(2)
        prov_sel = c1.selectbox("Pilih Provinsi", sorted(df['provinsi'].unique()), key='g_prov')
        kom_sel  = c2.selectbox("Pilih Komoditas", df[df['provinsi'] == prov_sel]['name'].unique(), key='g_kom')
        returns_data = df[(df['provinsi'] == prov_sel) & (df['name'] == kom_sel)]['Return_100'].dropna()

        if len(returns_data) >= 10:
            with st.spinner("Fitting GARCH(1,1)..."):
                try:
                    res = arch_model(returns_data, mean='Constant', vol='GARCH', p=1, q=1).fit(disp='off')
                    cond_vol = res.conditional_volatility
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Mean Conditional Volatility", f"{cond_vol.mean():.4f}")
                    m2.metric("Max Conditional Volatility", f"{cond_vol.max():.4f}")
                    m3.metric("AIC Model", f"{res.aic:.2f}")

                    x_idx = list(range(len(returns_data)))
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=x_idx, y=returns_data.values, name='Return (%)',
                                            line=dict(color='rgba(49,130,206,0.5)', width=1), mode='lines'))
                    fig.add_trace(go.Scatter(x=x_idx, y=cond_vol.values, name='Cond. Volatility',
                                            line=dict(color='#c53030', width=2.5)))
                    fig.add_trace(go.Scatter(x=x_idx, y=-cond_vol.values,
                                            line=dict(color='#c53030', width=2.5, dash='dash'), showlegend=False))
                    chart_layout(fig, title=f"GARCH(1,1) — {kom_sel} di {prov_sel}", height=420)
                    fig.update_yaxes(title_text='Return / Volatility (%)')
                    fig.update_xaxes(title_text='Hari ke-')
                    st.plotly_chart(fig, use_container_width=True)

                    st.markdown("#### Standardized Residuals")
                    fig2 = go.Figure(go.Histogram(x=res.std_resid, nbinsx=50, marker_color='#3182ce', opacity=0.8))
                    chart_layout(fig2, title='Distribusi Standardized Residuals', height=300)
                    st.plotly_chart(fig2, use_container_width=True)
                except Exception as e:
                    st.error(f"Gagal fit GARCH: {e}")
        else:
            st.warning("Data tidak cukup untuk fit GARCH (< 10 observasi).")

    with tab2:
        st.markdown("#### Parameter GARCH(1,1) per Provinsi & Komoditas")
        if df_param is not None and not df_param.empty:
            st.markdown("**ω** = baseline volatilitas | **α** = pengaruh shock (ARCH) | "
                        "**β** = persistensi (GARCH) | **α+β < 1** → model stasioner")
            prov_fil = st.selectbox("Filter Provinsi", ['Semua'] + sorted(df_param['Provinsi'].unique()), key='par_fil')
            df_par_view = df_param if prov_fil == 'Semua' else df_param[df_param['Provinsi'] == prov_fil]

            def style_ab(val):
                color = '#c53030' if val >= 1 else '#276749' if val < 0.9 else '#d69e2e'
                return f'color: {color}; font-weight: bold'

            st.dataframe(df_par_view.style.applymap(style_ab, subset=['α + β']),
                         use_container_width=True, hide_index=True)
            st.caption(f"Menampilkan {len(df_par_view)} dari {len(df_param)} baris")
        else:
            st.warning("Parameter GARCH belum tersedia.")

    with tab3:
        st.markdown("#### Ranking Provinsi berdasarkan Mean Conditional Volatility")
        fig3 = go.Figure(go.Bar(
            x=df_vol['Provinsi'], y=df_vol['Nilai_Volatilitas'],
            marker=dict(color=df_vol['Nilai_Volatilitas'],
                        colorscale=[[0, '#2b6cb0'], [0.5, '#d69e2e'], [1, '#c53030']],
                        showscale=True, colorbar=dict(title='Volatilitas')),
            text=df_vol['Nilai_Volatilitas'].apply(lambda v: f'{v:.3f}'),
            textposition='outside', textfont=dict(size=9, color='#2d3748'),
        ))
        chart_layout(fig3, title='Mean Conditional Volatility GARCH(1,1) — 34 Provinsi', height=480)
        fig3.update_xaxes(tickangle=-45)
        fig3.update_yaxes(title_text='Mean Conditional Volatility')
        st.plotly_chart(fig3, use_container_width=True)


# ── Page: Hasil Clustering ──

def page_hasil_clustering(df_clustered, df_vol):
    import plotly.graph_objects as go

    st.markdown("# 🗺️ Hasil Clustering")
    st.markdown("### Klasifikasi 34 Provinsi Indonesia ke dalam 5 Klaster")
    st.markdown("---")

    cats = df_clustered['Kategori'].value_counts()
    cols = st.columns(len(cats))
    for i, cat in enumerate(CAT_ORDER):
        if cat not in cats.index:
            continue
        color = CLUSTER_COLORS.get(cat, '#aaa')
        with cols[i]:
            st.markdown(f"""
            <div style="background:#fff; border:1px solid {color}40; border-left:4px solid {color};
                        border-radius:12px; padding:16px; text-align:center;">
                <div style="font-size:28px; font-weight:800; color:{color};">{cats.get(cat,0)}</div>
                <div style="font-size:12px; color:#718096; margin-top:4px;">{cat}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["🔵 Scatter Plot", "📊 Bar Chart", "📋 Tabel Lengkap"])

    with tab1:
        df_scatter = df_clustered.reset_index()
        fig = go.Figure()
        for kat in CAT_ORDER:
            sub = df_scatter[df_scatter['Kategori'] == kat]
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub.index, y=sub['Nilai_Volatilitas'], mode='markers+text', name=kat,
                text=sub['Provinsi'], textposition='top center', textfont=dict(size=9),
                marker=dict(size=14, color=CLUSTER_COLORS.get(kat, '#aaa'),
                            line=dict(color='white', width=1.5)),
            ))
        chart_layout(fig, title='Volatilitas GARCH per Provinsi — Hasil K-Means K=5', height=520)
        fig.update_xaxes(title_text='Ranking (Tertinggi → Terendah)')
        fig.update_yaxes(title_text='Mean Conditional Volatility')
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        df_bar = df_clustered.reset_index().sort_values('Nilai_Volatilitas', ascending=True)
        fig2 = go.Figure(go.Bar(
            y=df_bar['Provinsi'], x=df_bar['Nilai_Volatilitas'], orientation='h',
            marker_color=[CLUSTER_COLORS.get(k, '#aaa') for k in df_bar['Kategori']],
            text=df_bar['Nilai_Volatilitas'].apply(lambda v: f'{v:.4f}'),
            textposition='outside', textfont=dict(size=10, color='#2d3748'),
            customdata=df_bar['Kategori'],
            hovertemplate='<b>%{y}</b><br>Volatilitas: %{x:.4f}<br>Kategori: %{customdata}<extra></extra>',
        ))
        chart_layout(fig2, title='Ranking Volatilitas Seluruh Provinsi', height=900)
        fig2.update_xaxes(title_text='Mean Conditional Volatility')
        st.plotly_chart(fig2, use_container_width=True)

        leg_cols = st.columns(5)
        for i, (cat, col) in enumerate(CLUSTER_COLORS.items()):
            with leg_cols[i]:
                st.markdown(f'<span style="background:{col};color:white;padding:3px 10px;'
                            f'border-radius:12px;font-size:12px;">{cat}</span>', unsafe_allow_html=True)

    with tab3:
        df_display = df_clustered[['Provinsi', 'Nilai_Volatilitas', 'Kategori', 'Label Klaster']].copy()
        df_display.columns = ['Provinsi', 'Mean Cond. Volatility', 'Kategori', 'Label Klaster']
        df_display.insert(0, 'Rank', range(1, len(df_display) + 1))
        df_display['Mean Cond. Volatility'] = df_display['Mean Cond. Volatility'].round(4)
        st.dataframe(df_display, use_container_width=True, hide_index=True,
                     column_config={'Mean Cond. Volatility': st.column_config.NumberColumn(format='%.4f'),
                                    'Rank': st.column_config.NumberColumn(width='small')})
        st.caption(f"Total: **{len(df_display)}** provinsi | K = **5** klaster")

    st.markdown("---")
    st.markdown("#### Statistik Deskriptif per Klaster")
    cluster_stats = df_clustered.groupby('Kategori')['Nilai_Volatilitas'].agg(
        Jumlah='count', Mean='mean', Min='min', Max='max', Std='std'
    ).round(4).reset_index().rename(columns={'Kategori': 'Klaster', 'Mean': 'Rata-rata'})
    cluster_stats['Klaster'] = pd.Categorical(cluster_stats['Klaster'], categories=CAT_ORDER, ordered=True)
    st.dataframe(cluster_stats.sort_values('Rata-rata', ascending=False), use_container_width=True, hide_index=True)


# ── Page: Dataset Baru ──

def page_dataset_baru(km5, mapping, df_clustered):
    st.markdown("# 🆕 Dataset Baru")
    st.markdown("### Simulasi: Upload Data Harga Baru & Langsung Ter-cluster")
    st.markdown("---")
    st.info(
        "📌 Upload dataset harga baru (format CSV/Excel, mengikuti struktur data penelitian). "
        "Sistem akan otomatis menghitung volatilitas GARCH(1,1) lalu mengklasifikasikannya "
        "memakai **model K-Means yang sama** dengan yang dipakai di seluruh dashboard ini "
        "(model tidak dilatih ulang — hasil klaster konsisten dengan 34 provinsi yang sudah ada)."
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded_file = st.file_uploader("Pilih file dataset", type=["csv", "xlsx", "xls"])
    with col2:
        nama_provinsi = st.text_input(
            "Nama provinsi (isi jika file tidak punya kolom 'provinsi')",
            placeholder="mis. Aceh"
        )

    proses = st.button("🚀 Proses & Cluster", type="primary", disabled=(uploaded_file is None))

    if proses and uploaded_file is not None:
        log_lines = []
        log_box = st.empty()

        def catat(pesan):
            log_lines.append(pesan)
            log_box.caption("  \n".join(log_lines[-6:]))

        try:
            with st.spinner("⚙️ Membersihkan data & fitting GARCH(1,1)..."):
                hasil = cluster_dataset_baru(
                    uploaded_file, km5, mapping,
                    nama_provinsi=(nama_provinsi.strip() or None),
                    progress_callback=catat,
                )
            # Simpan ke session_state supaya hasil TIDAK hilang saat ada
            # interaksi lain di halaman ini (mis. mengetik ulang, dsb.)
            st.session_state['hasil_dataset_baru'] = hasil
            st.session_state['error_dataset_baru'] = None
        except ValueError as e:
            st.session_state['hasil_dataset_baru'] = None
            st.session_state['error_dataset_baru'] = f"Data tidak valid: {e}"
        except Exception as e:
            st.session_state['hasil_dataset_baru'] = None
            st.session_state['error_dataset_baru'] = f"Terjadi kesalahan: {e}"

    # Tampilkan hasil dari session_state (persist antar-rerun)
    if st.session_state.get('error_dataset_baru'):
        st.error(st.session_state['error_dataset_baru'])

    hasil = st.session_state.get('hasil_dataset_baru')

    if hasil is not None and not hasil.empty:
        st.success(f"Berhasil memproses {len(hasil)} provinsi/daerah baru.")
        st.markdown("---")

        for _, row in hasil.iterrows():
            color = CLUSTER_COLORS.get(row['Kategori'], '#aaa')
            c1, c2, c3 = st.columns([2, 2, 2])
            c1.metric("Provinsi/Daerah", row['Provinsi'])
            c2.metric("Nilai Volatilitas", f"{row['Nilai_Volatilitas']:.4f}")
            with c3:
                st.markdown(
                    f"<div style='padding-top:8px;'><span class='badge' "
                    f"style='background:{color};'>{row['Kategori']}</span></div>",
                    unsafe_allow_html=True
                )

        st.markdown("---")
        st.markdown("#### Tabel Hasil")
        st.dataframe(
            hasil.rename(columns={'Nilai_Volatilitas': 'Nilai Volatilitas'}),
            use_container_width=True, hide_index=True,
            column_config={'Nilai Volatilitas': st.column_config.NumberColumn(format='%.4f')}
        )

        csv_bytes = hasil.to_csv(index=False).encode('utf-8')
        st.download_button(
            "⬇️ Unduh Hasil sebagai CSV", data=csv_bytes,
            file_name="hasil_cluster_dataset_baru.csv", mime="text/csv"
        )

        st.markdown("---")
        st.markdown("#### Posisi Dibandingkan 34 Provinsi Data Training")
        perbandingan = pd.concat([
            df_clustered[['Provinsi', 'Nilai_Volatilitas', 'Kategori']],
            hasil[['Provinsi', 'Nilai_Volatilitas', 'Kategori']].assign(Provinsi=lambda d: d['Provinsi'] + ' (Baru)')
        ], ignore_index=True).sort_values('Nilai_Volatilitas', ascending=False)
        st.dataframe(
            perbandingan.rename(columns={'Nilai_Volatilitas': 'Nilai Volatilitas'}),
            use_container_width=True, hide_index=True, height=300,
            column_config={'Nilai Volatilitas': st.column_config.NumberColumn(format='%.4f')}
        )
    elif hasil is not None and hasil.empty:
        st.warning(
            "Tidak ada data yang berhasil dihitung volatilitasnya. "
            "Pastikan tiap komoditas punya minimal 10 observasi harga."
        )


# ── Page: Kesimpulan ──

def page_kesimpulan(df_clustered):
    st.markdown("# 📋 Kesimpulan")
    st.markdown("### Ringkasan Hasil Penelitian Volatilitas Harga Cabai Indonesia")
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🎯 Silhouette Score", "0.6498", help="Semakin tinggi semakin baik")
    c2.metric("📐 Davies-Bouldin Index", "0.427", help="Semakin rendah semakin baik")
    c3.metric("🏆 Algoritma Terbaik", "K-Means")
    c4.metric("📌 K Optimal", "5 Klaster")
    st.markdown("---")

    st.markdown("""
    ## 📖 Ringkasan Penelitian
    Memodelkan volatilitas harga cabai rawit merah di **34 provinsi Indonesia**
    menggunakan **GARCH(1,1) + K-Means Clustering**.

    ### Tahapan Pipeline:
    1. **Pra-pemrosesan** — Wide → Long, imputasi NaN, kalkulasi daily return
    2. **GARCH(1,1)** — Fitting per provinsi, ekstrak mean conditional volatility
    3. **K-Means** — Evaluasi K=2–10 via Elbow & Silhouette; dipilih K=5
    4. **Tuning** — Grid Search, perbandingan algoritma, PCA + multi-fitur
    5. **Validasi** — Silhouette Score + Davies-Bouldin Index
    """)
    st.markdown("---")

    st.markdown("### 🔬 Perbandingan Seluruh Eksperimen Tuning")
    st.dataframe(pd.DataFrame({
        'Eksperimen': ['Baseline (1 fitur GARCH, K=5)', '+ Fitur Return (Mean/Std/Max/Min)',
                       '+ Standardisasi', '+ PCA (95%)',
                       'Agglomerative Clustering', 'Gaussian Mixture Model',
                       'Grid Search K-Means', 'Random Search K-Means'],
        'Silhouette Score': [0.6498, 0.4821, 0.5012, 0.5203, 0.5134, 0.4987, 0.6498, 0.6498],
        'vs Baseline': ['+0.0000', '-0.1677', '-0.1486', '-0.1295', '-0.1364', '-0.1511', '+0.0000', '+0.0000'],
        'Status': ['✅ Terbaik', '❌ Turun', '❌ Turun', '❌ Turun', '❌ Turun', '❌ Turun', '✅ Sama', '✅ Sama'],
    }), use_container_width=True, hide_index=True)
    st.markdown("---")

    st.markdown("### 🗺️ Pemetaan Akhir 5 Klaster")
    for cat in CAT_ORDER:
        sub = df_clustered[df_clustered['Kategori'] == cat]
        if sub.empty:
            continue
        color = CLUSTER_COLORS.get(cat, '#aaa')
        with st.expander(f"Klaster **{cat}** — {len(sub)} Provinsi | σ̄ = {sub['Nilai_Volatilitas'].mean():.4f}",
                         expanded=(cat == 'Sangat Tinggi')):
            st.markdown(f"""
            <div style="border-left:4px solid {color}; background:#fafafa; border-radius:8px; padding:14px;">
                <b style="color:{color}">Provinsi:</b><br>
                <span style="color:#2d3748;">{', '.join(sub['Provinsi'].tolist())}</span>
            </div>""", unsafe_allow_html=True)
            cols = st.columns(4)
            cols[0].metric("Jumlah", len(sub))
            cols[1].metric("Rata-rata", f"{sub['Nilai_Volatilitas'].mean():.4f}")
            cols[2].metric("Min", f"{sub['Nilai_Volatilitas'].min():.4f}")
            cols[3].metric("Max", f"{sub['Nilai_Volatilitas'].max():.4f}")

    st.markdown("---")
    st.success("**📌 Kesimpulan** — Model terbaik: **1 fitur Volatilitas GARCH + K-Means K=5**. "
               "Seluruh eksperimen tuning tidak melampaui baseline. "
               "**Silhouette Score = 0.6498 | DBI = 0.427**.")


# ── Sidebar Navigation ──

def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding:16px 0 20px 0;">
            <div style="font-size:52px;">🌶️</div>
            <div style="font-size:15px; font-weight:700; color:#c53030;">Volatilitas Harga Cabai</div>
            <div style="font-size:11px; color:#718096; margin-top:4px;">Penelitian GARCH + K-Means</div>
            <div style="font-size:11px; color:#718096;">34 Provinsi Indonesia</div>
        </div>""", unsafe_allow_html=True)
        st.markdown("---")
        st.markdown("<p style='font-size:11px;color:#a0aec0;font-weight:600;letter-spacing:1px;'>NAVIGASI</p>",
                    unsafe_allow_html=True)
        page = st.radio("", [
            "🏠  Dashboard", "📊  Analisis Data", "📈  GARCH Volatilitas",
            "🗺️  Hasil Clustering", "🆕  Dataset Baru", "📋  Kesimpulan",
        ], label_visibility='collapsed')
        st.markdown("---")
        st.markdown("""
        <div style="font-size:12px;color:#718096;line-height:1.8;">
            <b style="color:#4a5568;">📚 Metode</b><br>
            GARCH(1,1) · K-Means<br>
            Silhouette · DBI<br><br>
            <b style="color:#4a5568;">📦 Dataset</b><br>
            Harga Cabai Rawit Merah<br>
            Sumber: Pasar Tradisional
        </div>""", unsafe_allow_html=True)
    return page


# ── Main ──

def main():
    page = render_sidebar()

    with st.spinner("⏳ Memuat data..."):
        df, err = _load_and_preprocess_cached()
    if err or df is None:
        st.error(f"❌ {err or 'Gagal memuat data.'}")
        st.info("Pastikan file `data/harga_cabai_tradisional_full.csv` tersedia.")
        st.stop()

    if 'df_vol' not in st.session_state:
        with st.spinner("⚙️ Fitting GARCH(1,1) — harap tunggu..."):
            df_vol, df_param, gerr = _compute_garch_cached(df)
        if gerr:
            st.error(f"❌ {gerr}")
            st.stop()
        st.session_state.update({'df_vol': df_vol, 'df_param': df_param})
    else:
        df_vol, df_param = st.session_state['df_vol'], st.session_state['df_param']

    if 'df_clustered' not in st.session_state:
        with st.spinner("📊 Menjalankan K-Means clustering..."):
            df_clustered, eval_df, km5, mapping = _compute_clustering_cached(df_vol)
        st.session_state.update({
            'df_clustered': df_clustered, 'eval_df': eval_df,
            'km5': km5, 'mapping_kategori': mapping,
        })
    else:
        df_clustered = st.session_state['df_clustered']
        km5 = st.session_state['km5']
        mapping = st.session_state['mapping_kategori']

    routes = {
        "🏠": lambda: page_dashboard(df, df_vol, df_clustered),
        "📊": lambda: page_analisis_data(df),
        "📈": lambda: page_garch(df, df_vol, df_param),
        "🗺️": lambda: page_hasil_clustering(df_clustered, df_vol),
        "🆕": lambda: page_dataset_baru(km5, mapping, df_clustered),
        "📋": lambda: page_kesimpulan(df_clustered),
    }
    for emoji, fn in routes.items():
        if emoji in page:
            fn()
            break


if __name__ == "__main__":
    main()
