"""
pipeline.py
====================================================================
Modul pipeline data & model untuk analisis Volatilitas Harga Cabai
Indonesia (GARCH(1,1) + K-Means Clustering).

Modul ini SENGAJA tidak punya dependensi ke Streamlit sama sekali,
supaya:
  1. Bisa dites/dipakai ulang secara independen (unit test, notebook,
     script batch, dsb.) tanpa perlu menjalankan aplikasi web.
  2. Pemisahan tanggung jawab jelas: pipeline.py = "otak" (data & model),
     app.py = "wajah" (UI Streamlit + caching).

Catatan soal caching:
  Fungsi-fungsi di sini TIDAK didekorasi dengan @st.cache_data.
  Caching dipasang di app.py sebagai wrapper tipis di sekitar
  fungsi-fungsi ini (lihat _load_and_preprocess_cached,
  _compute_garch_cached, _compute_clustering_cached di app.py).
"""

import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')


# Urutan kategori klaster, dari volatilitas tertinggi ke terendah.
# Dipakai di pipeline (compute_clustering, untuk pemetaan label->kategori)
# maupun di app.py (untuk urutan tampilan di UI).
CAT_ORDER = ['Sangat Tinggi', 'Tinggi', 'Sedang', 'Rendah', 'Sangat Rendah']


# ────────────────────────────────────────────────────────────────
# Pipeline Utama — Data 34 Provinsi
# ────────────────────────────────────────────────────────────────

def load_and_preprocess(csv_path='data/harga_cabai_tradisional_full.csv'):
    """
    Membaca CSV harga cabai (format wide: satu kolom per tanggal),
    mengubahnya ke format long, membersihkan nilai harga, mengisi
    nilai kosong (ffill/bfill per provinsi+komoditas), lalu menghitung
    daily return.

    Returns
    -------
    (df_bersih, error_message) — error_message bernilai None jika sukses.
    """
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        return None, "File CSV tidak ditemukan di folder `data/`."

    kolom_dasar = ['no', 'name', 'level', 'provinsi']
    kolom_tanggal = [c for c in df.columns if c not in kolom_dasar]
    df_long = pd.melt(df, id_vars=kolom_dasar, value_vars=kolom_tanggal, var_name='Tanggal', value_name='Harga')
    df_long['Harga'] = df_long['Harga'].astype(str).str.replace(',', '', regex=False).str.strip()
    df_long['Harga'] = df_long['Harga'].replace({'-': np.nan, '': np.nan, 'nan': np.nan})
    df_long['Harga'] = pd.to_numeric(df_long['Harga'], errors='coerce')
    df_long['Tanggal'] = pd.to_datetime(df_long['Tanggal'], format='%d/%m/%Y')
    df_long = df_long.sort_values(['provinsi', 'name', 'Tanggal']).reset_index(drop=True)
    df_long['Harga'] = df_long.groupby(['provinsi', 'name'])['Harga'].transform(lambda x: x.ffill().bfill())
    df_long['Return'] = df_long.groupby(['provinsi', 'name'])['Harga'].pct_change()
    df_bersih = df_long.dropna(subset=['Return']).reset_index(drop=True)
    df_bersih['Return_100'] = df_bersih['Return'] * 100
    return df_bersih, None


def compute_garch(df):
    """
    Fitting GARCH(1,1) per provinsi & komoditas, lalu mengambil rata-rata
    conditional volatility per provinsi (rata-rata antar komoditas).

    Returns
    -------
    (df_vol, df_param, error_message)
    """
    try:
        from arch import arch_model
    except ImportError:
        return None, None, "Library `arch` belum terinstall. Jalankan: pip install arch"

    hasil_vol, hasil_param = [], []
    for prov in df['provinsi'].unique():
        df_prov = df[df['provinsi'] == prov]
        vol_list = []
        for komoditas in df_prov['name'].unique():
            returns = df_prov[df_prov['name'] == komoditas]['Return_100'].dropna()
            if len(returns) < 10:
                continue
            try:
                res = arch_model(returns, mean='Constant', vol='GARCH', p=1, q=1).fit(disp='off')
                vol_list.append(res.conditional_volatility.mean())
                omega = res.params.get('omega')
                alpha = res.params.get('alpha[1]')
                beta = res.params.get('beta[1]')
                if all(v is not None for v in [omega, alpha, beta]):
                    hasil_param.append({
                        'Provinsi': prov, 'Komoditas': komoditas,
                        'Omega (ω)': round(float(omega), 6),
                        'Alpha (α)': round(float(alpha), 6),
                        'Beta (β)': round(float(beta), 6),
                        'α + β': round(float(alpha) + float(beta), 6),
                    })
            except Exception:
                pass
        if vol_list:
            hasil_vol.append({'Provinsi': prov, 'Nilai_Volatilitas': np.mean(vol_list)})

    df_vol = pd.DataFrame(hasil_vol).sort_values('Nilai_Volatilitas', ascending=False).reset_index(drop=True)
    return df_vol, pd.DataFrame(hasil_param), None


def compute_clustering(df_vol):
    """
    Evaluasi K=2..10 (Elbow & Silhouette), lalu fitting final K-Means
    dengan K=5 dan memetakan tiap klaster ke kategori (CAT_ORDER)
    berdasarkan urutan centroid.

    Returns
    -------
    (df_clustered, eval_df, km5_model, mapping_label_ke_kategori)
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    X = df_vol['Nilai_Volatilitas'].values.reshape(-1, 1)
    inertia_vals, silhouette_vals = [], []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertia_vals.append(km.inertia_)
        silhouette_vals.append(silhouette_score(X, km.labels_))

    eval_df = pd.DataFrame({'K': list(range(2, 11)), 'Inertia': inertia_vals, 'Silhouette Score': silhouette_vals})

    km5 = KMeans(n_clusters=5, random_state=42, n_init=100)
    labels = km5.fit_predict(X)
    df_clustered = df_vol.copy()
    df_clustered['Label Klaster'] = labels
    centroid_map = {i: km5.cluster_centers_[i][0] for i in range(5)}
    sorted_clusters = sorted(centroid_map, key=centroid_map.get)
    mapping = {sorted_clusters[i]: CAT_ORDER[::-1][i] for i in range(5)}
    df_clustered['Kategori'] = df_clustered['Label Klaster'].map(mapping)
    df_clustered = df_clustered.sort_values('Nilai_Volatilitas', ascending=False).reset_index(drop=True)
    df_clustered.index += 1
    return df_clustered, eval_df, km5, mapping


# ────────────────────────────────────────────────────────────────
# Pipeline Tambahan — Dataset Baru (Simulasi Upload)
# Fungsi-fungsi ini sengaja tidak memakai caching apa pun karena
# inputnya (file upload) berbeda setiap kali dipanggil.
# ────────────────────────────────────────────────────────────────

def _baca_file_upload(uploaded_file, sheet_name=0):
    nama = uploaded_file.name.lower()
    if nama.endswith(('.xlsx', '.xls')):
        return pd.read_excel(uploaded_file, sheet_name=sheet_name)
    elif nama.endswith('.csv'):
        return pd.read_csv(uploaded_file)
    else:
        raise ValueError("Format file tidak didukung. Gunakan .csv, .xlsx, atau .xls.")


def bersihkan_dataset_baru(uploaded_file, nama_provinsi=None, sheet_name=0):
    """
    Membersihkan dataset baru hasil upload menjadi format long yang sama
    dengan pipeline utama (load_and_preprocess), termasuk menangani file
    yang tidak punya kolom 'provinsi'/'level'/'no' dan header tanggal
    yang ada spasi ekstra (mis. '06/ 04/ 2021').
    """
    df_raw = _baca_file_upload(uploaded_file, sheet_name=sheet_name)

    mapping_kolom = {}
    for c in df_raw.columns:
        c_bersih = str(c).strip().lower()
        if 'komoditas' in c_bersih or c_bersih == 'name':
            mapping_kolom[c] = 'name'
        elif c_bersih in ['no', 'no.']:
            mapping_kolom[c] = 'no'
        elif c_bersih == 'level':
            mapping_kolom[c] = 'level'
        elif c_bersih == 'provinsi':
            mapping_kolom[c] = 'provinsi'
    df_raw = df_raw.rename(columns=mapping_kolom)

    if 'name' not in df_raw.columns:
        raise ValueError("Kolom nama komoditas tidak ditemukan di file ini.")

    if 'provinsi' not in df_raw.columns:
        if not nama_provinsi:
            raise ValueError(
                "File ini tidak memiliki kolom 'provinsi'. Isi nama provinsi/daerah "
                "pada kolom yang tersedia di form sebelum memproses."
            )
        df_raw['provinsi'] = nama_provinsi

    if 'level' not in df_raw.columns:
        df_raw['level'] = 'item'
    if 'no' not in df_raw.columns:
        df_raw['no'] = range(1, len(df_raw) + 1)

    kolom_wajib = ['no', 'name', 'level', 'provinsi']
    kolom_tanggal_asli = [c for c in df_raw.columns if c not in kolom_wajib]
    rename_tanggal = {c: re.sub(r'\s+', '', str(c)) for c in kolom_tanggal_asli}
    df_raw = df_raw.rename(columns=rename_tanggal)
    kolom_tanggal = list(rename_tanggal.values())

    df_long = pd.melt(df_raw, id_vars=kolom_wajib, value_vars=kolom_tanggal,
                       var_name='Tanggal', value_name='Harga')

    df_long['Harga'] = (
        df_long['Harga'].astype(str).str.replace(',', '', regex=False).str.strip()
        .replace({'-': np.nan, '': np.nan, 'nan': np.nan})
    )
    df_long['Harga'] = pd.to_numeric(df_long['Harga'], errors='coerce')
    df_long['Tanggal'] = pd.to_datetime(df_long['Tanggal'], dayfirst=True, errors='coerce')
    df_long = df_long.sort_values(['provinsi', 'name', 'Tanggal'])
    df_long['Harga'] = df_long.groupby(['provinsi', 'name'])['Harga'].transform(lambda x: x.ffill().bfill())
    df_long['Return'] = df_long.groupby(['provinsi', 'name'])['Harga'].pct_change()
    df_long = df_long.dropna(subset=['Return']).reset_index(drop=True)
    df_long['Return_100'] = df_long['Return'] * 100
    return df_long


def hitung_volatilitas_dataset_baru(df_bersih, minimal_observasi=10, progress_callback=None):
    from arch import arch_model

    hasil = []
    for prov in df_bersih['provinsi'].unique():
        temp = df_bersih[df_bersih['provinsi'] == prov]
        vol = []
        for komoditas in temp['name'].unique():
            returns = temp[temp['name'] == komoditas]['Return_100'].dropna()
            if len(returns) < minimal_observasi:
                if progress_callback:
                    progress_callback(f"Dilewati: {prov} - {komoditas} (observasi < {minimal_observasi})")
                continue
            try:
                res = arch_model(returns, mean='Constant', vol='GARCH', p=1, q=1).fit(disp='off')
                vol.append(res.conditional_volatility.mean())
            except Exception as e:
                if progress_callback:
                    progress_callback(f"Gagal: {prov} - {komoditas} ({e})")
        if vol:
            hasil.append({'Provinsi': prov, 'Nilai_Volatilitas': np.mean(vol)})

    return pd.DataFrame(hasil)


def cluster_dataset_baru(uploaded_file, km5, mapping, nama_provinsi=None, sheet_name=0, progress_callback=None):
    """
    Memproses dataset baru end-to-end dan meng-cluster-kannya memakai
    model K-Means (km5) yang SUDAH dilatih dari data 34 provinsi —
    model TIDAK dilatih ulang, hanya .predict() (konsisten dengan
    definisi klaster yang sudah ada di dashboard utama).
    """
    df_bersih = bersihkan_dataset_baru(uploaded_file, nama_provinsi=nama_provinsi, sheet_name=sheet_name)
    df_vol_baru = hitung_volatilitas_dataset_baru(df_bersih, progress_callback=progress_callback)

    if df_vol_baru.empty:
        return None

    X_baru = df_vol_baru[['Nilai_Volatilitas']].values
    df_vol_baru['Label Klaster'] = km5.predict(X_baru)
    df_vol_baru['Kategori'] = df_vol_baru['Label Klaster'].map(mapping)
    df_vol_baru = df_vol_baru.sort_values('Nilai_Volatilitas', ascending=False).reset_index(drop=True)
    return df_vol_baru
