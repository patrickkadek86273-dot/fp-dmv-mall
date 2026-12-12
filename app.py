import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.stats import kruskal, chi2_contingency
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)

INC, SPD = "Annual Income (k$)", "Spending Score (1-100)"
WARNA = ["#2a78d6", "#eb6834", "#1baa7a", "#eda100", "#e87ba4", "#7a5cc7", "#6b7a8f"]
STRATEGI = {
    "Pendapatan Tinggi, Belanja Tinggi": "Program loyalitas premium, akses awal produk baru, layanan eksklusif.",
    "Pendapatan Tinggi, Belanja Rendah": "Penawaran bernilai/kualitas, undangan event, rekomendasi personal.",
    "Menengah": "Promo musiman, paket bundling, program poin.",
    "Pendapatan Rendah, Belanja Tinggi": "Diskon terjadwal, cashback, program poin yang mudah ditukar.",
    "Pendapatan Rendah, Belanja Rendah": "Voucher hemat, promo kebutuhan harian.",
}

def nama(inc, spd):
    if 40 <= inc <= 70 and 35 <= spd <= 65:
        return "Menengah"
    return ("Pendapatan Tinggi" if inc > 60 else "Pendapatan Rendah") + ", " + ("Belanja Tinggi" if spd > 50 else "Belanja Rendah")

@st.cache_resource
def latih():
    df = pd.read_csv(Path(__file__).parent / "Mall_Customers.csv")
    sc = StandardScaler().fit(df[[INC, SPD]])
    X = sc.transform(df[[INC, SPD]])
    km = KMeans(5, n_init=25, random_state=42).fit(X)
    peta = {i: nama(*c) for i, c in enumerate(sc.inverse_transform(km.cluster_centers_))}
    df["Segmen"] = [peta[i] for i in km.labels_]
    hc = AgglomerativeClustering(5, linkage="ward").fit_predict(X)
    # samakan nama segmen hierarki dengan K-Means (berdasarkan irisan terbanyak)
    peta_hc = {h: df.loc[hc == h, "Segmen"].mode()[0] for h in range(5)}
    df["Segmen_Hierarki"] = [peta_hc[h] for h in hc]
    rows = []
    for k in range(2, 11):
        for m, l in [("K-Means", KMeans(k, n_init=25, random_state=42).fit_predict(X)),
                     ("Hierarchical (Ward)", AgglomerativeClustering(k, linkage="ward").fit_predict(X))]:
            rows.append([m, k, silhouette_score(X, l), davies_bouldin_score(X, l), calinski_harabasz_score(X, l)])
    ev = pd.DataFrame(rows, columns=["Metode", "k", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz"])
    ari = adjusted_rand_score(km.labels_, hc)
    return df, sc, km, peta, X, ev, ari

def legenda(names):
    st.markdown(" &nbsp; ".join(f"<span style='color:{w}'>●</span> {n}" for w, n in zip(WARNA, sorted(names))),
                unsafe_allow_html=True)

def scatter(data, kolom, judul):
    urut = sorted(data[kolom].unique())
    return alt.Chart(data).mark_point(filled=True, size=60, opacity=.85).encode(
        x=alt.X(INC, title="Pendapatan tahunan (k$)"), y=alt.Y(SPD, title="Skor belanja"),
        color=alt.Color(kolom, title="Segmen", scale=alt.Scale(domain=urut, range=WARNA),
                        legend=None),
        shape=alt.Shape(kolom, legend=None),
        tooltip=["CustomerID", "Gender", "Age", INC, SPD, kolom]).properties(title=judul, height=360)

st.set_page_config(page_title="Segmentasi Pelanggan Mall", layout="wide")
df, sc, km, peta, X, ev, ari = latih()

st.title("Segmentasi Pelanggan Mall")
st.caption("Final Project Data Mining dan Visualisasi · K-Means vs Agglomerative Hierarchical Clustering")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah pelanggan", len(df))
c2.metric("Rata-rata usia", f"{df['Age'].mean():.1f} th")
c3.metric("Rata-rata pendapatan", f"{df[INC].mean():.1f} k$")
c4.metric("Rata-rata skor belanja", f"{df[SPD].mean():.1f}")

t0, t1, t2, t3, t4 = st.tabs(["Pengenalan", "Segmen", "Perbandingan Metode", "Prediksi Pelanggan Baru", "Data"])

with t0:
    st.subheader("Tentang aplikasi ini")
    st.write("Dashboard ini mengelompokkan 200 pelanggan mall ke dalam **5 segmen** berdasarkan "
             "**pendapatan tahunan** dan **skor belanja**, lalu memberi saran promosi untuk tiap segmen.")
    a, b, c = st.columns(3)
    a.markdown("**1. Segmen**\n\nPeta pelanggan, profil tiap segmen, dan saran strategi pemasaran.")
    b.markdown("**2. Perbandingan Metode**\n\nK-Means dan Agglomerative Hierarchical dibandingkan dengan tiga metrik evaluasi.")
    c.markdown("**3. Prediksi**\n\nMasukkan pendapatan dan skor belanja, aplikasi menunjukkan segmen pelanggan baru.")
    st.subheader("Alur analisis")
    st.markdown("`Data (200 pelanggan)` → `Preprocessing & standardisasi` → `Clustering (K-Means, Hierarchical)` "
                "→ `Evaluasi (Silhouette, DBI, CH)` → `Profil segmen` → `Rekomendasi promosi`")
    st.subheader("Cara membaca")
    st.markdown("- **Pendapatan** dalam ribu dolar per tahun; **skor belanja** 1–100 (makin tinggi makin sering belanja).\n"
                "- Nama segmen diberikan oleh peneliti berdasarkan rata-rata tiap cluster.\n"
                "- Strategi promosi adalah **rekomendasi** berdasarkan profil segmen, belum diuji efeknya.")

    st.subheader("Keterbatasan")
    st.markdown("- Data hanya **200 pelanggan** dengan sedikit variabel, sehingga belum tentu berlaku untuk mall lain.\n"
                "- Dataset tidak memuat riwayat promosi, sehingga **efektivitas strategi belum diuji**. Pengujian lanjutan dapat memakai A/B testing.\n"
                "- Prediksi pelanggan baru memakai K-Means (pusat cluster terdekat); Agglomerative tidak punya fungsi prediksi bawaan.")

with t1:
    st.altair_chart(scatter(df, "Segmen", "Segmen pelanggan (K-Means, k = 5)").interactive(), width="stretch")
    legenda(STRATEGI)
    prof = df.groupby("Segmen").agg(Jumlah=("CustomerID", "size"), Usia=("Age", "mean"),
                                    Pendapatan=(INC, "mean"), Skor_Belanja=(SPD, "mean")).round(1)
    prof["Persen"] = (prof.Jumlah / len(df) * 100).round(1)
    st.subheader("Strategi promosi per segmen")
    st.caption("Rekomendasi berdasarkan profil segmen; efeknya belum diuji.")
    nama_urut = sorted(STRATEGI)
    for baris in (nama_urut[:3], nama_urut[3:]):
        kolom = st.columns(3)
        for kol, n in zip(kolom, baris):
            with kol.container(border=True):
                p = prof.loc[n]
                w = WARNA[nama_urut.index(n)]
                st.markdown(f"<span style='color:{w}'>●</span> **{n}**", unsafe_allow_html=True)
                st.caption(f"{int(p.Jumlah)} pelanggan ({p.Persen}%) · usia {p.Usia} th · pendapatan {p.Pendapatan} k$ · skor {p.Skor_Belanja}")
                st.write(STRATEGI[n])
    st.subheader("Profil usia dan gender")
    pa, pb = st.columns(2)
    with pa:
        st.altair_chart(alt.Chart(df).mark_boxplot(size=26).encode(
            y=alt.Y("Segmen:N", title=None, sort=nama_urut, axis=alt.Axis(labelLimit=260)),
            x=alt.X("Age:Q", title="Usia"),
            color=alt.Color("Segmen:N", scale=alt.Scale(domain=nama_urut, range=WARNA[:5]), legend=None)
        ).properties(title="Sebaran usia per segmen", height=300), width="stretch")
    with pb:
        g = df.groupby(["Segmen", "Gender"]).size().reset_index(name="n")
        g["Persen"] = g.n / g.groupby("Segmen").n.transform("sum") * 100
        st.altair_chart(alt.Chart(g).mark_bar().encode(
            y=alt.Y("Segmen:N", title=None, sort=nama_urut, axis=alt.Axis(labelLimit=260)),
            x=alt.X("Persen:Q", title="Persen (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Gender:N", scale=alt.Scale(domain=["Female", "Male"], range=["#e87ba4", "#2a78d6"])),
            tooltip=["Segmen", "Gender", alt.Tooltip("Persen:Q", format=".1f")]
        ).properties(title="Proporsi gender per segmen", height=300), width="stretch")
    h = kruskal(*[x.Age for _, x in df.groupby("Segmen")])
    chi = chi2_contingency(pd.crosstab(df.Segmen, df.Gender))
    st.info(f"**Uji Kruskal-Wallis (usia antar segmen):** H = {h.statistic:.1f}, p = {h.pvalue:.1e} → usia berbeda signifikan.  \n"
            f"**Uji Chi-square (gender antar segmen):** p = {chi[1]:.2f} → gender tidak berbeda signifikan.")
    with st.expander("Tabel profil segmen"):
        st.dataframe(prof, width="stretch")

with t2:
    k = st.slider("Jumlah cluster (k)", 3, 7, 5, help="k = 5 adalah pilihan terbaik menurut Silhouette")
    if k == 5:
        d = df[["CustomerID", "Gender", "Age", INC, SPD, "Segmen", "Segmen_Hierarki"]].copy()
        a_col, b_col = "Segmen", "Segmen_Hierarki"
    else:
        kmk = KMeans(k, n_init=25, random_state=42).fit(X)
        hck = AgglomerativeClustering(k, linkage="ward").fit_predict(X)
        d = df[["CustomerID", "Gender", "Age", INC, SPD]].copy()
        d["Segmen"] = [f"Cluster {i+1}" for i in kmk.labels_]
        pm = {h: pd.Series(kmk.labels_[hck == h]).mode()[0] for h in range(k)}
        d["Segmen_Hierarki"] = [f"Cluster {pm[h]+1}" for h in hck]
        a_col, b_col = "Segmen", "Segmen_Hierarki"
        st.caption("Untuk k selain 5, cluster tidak diberi nama segmen.")
    ek = ev[ev.k == k].set_index("Metode").round(3)
    st.subheader(f"K-Means vs Agglomerative Hierarchical (k = {k})")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Silhouette K-Means", ek.loc["K-Means", "Silhouette"], f"{ek.loc['K-Means','Silhouette']-ek.loc['Hierarchical (Ward)','Silhouette']:+.3f} vs Hierarki")
    m2.metric("Davies-Bouldin K-Means", ek.loc["K-Means", "Davies-Bouldin"])
    m3.metric("Calinski-Harabasz K-Means", ek.loc["K-Means", "Calinski-Harabasz"])
    m4.metric("Kesamaan hasil (ARI)", f"{adjusted_rand_score(d[a_col], d[b_col]):.3f}")
    st.dataframe(ek.drop(columns="k"), width="stretch")
    st.caption("Silhouette dan Calinski-Harabasz: makin tinggi makin baik. Davies-Bouldin: makin rendah makin baik.")
    l, r = st.columns(2)
    with l:
        st.altair_chart(scatter(d, a_col, "K-Means"), width="stretch")
    with r:
        st.altair_chart(scatter(d, b_col, "Agglomerative Hierarchical (Ward)"), width="stretch")
    legenda(d[a_col].unique())
    beda = int((d[a_col] != d[b_col]).sum())
    st.info(f"Dari 200 pelanggan, **{beda}** masuk cluster berbeda antara kedua metode ({(200-beda)/200*100:.1f}% sama).")
    g1, g2 = st.columns(2)
    with g1:
        st.altair_chart(alt.Chart(ev).mark_line(point=True).encode(
            x=alt.X("k:O", title="Jumlah cluster (k)"), y=alt.Y("Silhouette:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("Metode:N", scale=alt.Scale(domain=["K-Means", "Hierarchical (Ward)"], range=WARNA[:2])),
            tooltip=["Metode", "k", alt.Tooltip("Silhouette:Q", format=".3f")]).properties(
            title="Silhouette tiap jumlah cluster", height=320), width="stretch")
    with g2:
        ik = pd.DataFrame({"k": range(2, 11), "Inertia": [KMeans(i, n_init=25, random_state=42).fit(X).inertia_ for i in range(2, 11)]})
        st.altair_chart(alt.Chart(ik).mark_line(point=True, color=WARNA[0]).encode(
            x=alt.X("k:O", title="Jumlah cluster (k)"), y=alt.Y("Inertia:Q"),
            tooltip=["k", alt.Tooltip("Inertia:Q", format=".1f")]).properties(
            title="Elbow K-Means", height=320), width="stretch")
    st.markdown("**Dendrogram (Ward)**")
    Z = linkage(X, "ward"); n = len(X)
    cut = (Z[n - k - 1, 2] + Z[n - k, 2]) / 2
    fig, ax = plt.subplots(figsize=(11, 3.2))
    dendrogram(Z, no_labels=True, ax=ax, color_threshold=0, above_threshold_color="#7a8794")
    ax.axhline(cut, color="#eb6834", linestyle="--", linewidth=1.5, label=f"Potongan untuk k = {k}")
    ax.legend(frameon=False); ax.set_ylabel("Jarak"); ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)

with t3:
    inc = st.number_input("Pendapatan tahunan (k$)", 15, 137, 60)
    spd = st.slider("Skor belanja", 1, 99, 50)
    label = km.predict(sc.transform(pd.DataFrame([[inc, spd]], columns=[INC, SPD])))[0]
    st.success(f"Segmen: **{peta[label]}**")
    st.write("Saran pemasaran:", STRATEGI[peta[label]])
    baru = pd.DataFrame({INC: [inc], SPD: [spd], "Label": ["Pelanggan baru"]})
    dasar = alt.Chart(baru).encode(x=INC, y=SPD, tooltip=["Label", INC, SPD])
    titik = (dasar.mark_point(shape="circle", size=1400, strokeWidth=3, color="#111", filled=False)
             + dasar.mark_point(shape="cross", size=500, strokeWidth=4, color="#111"))
    st.altair_chart(scatter(df, "Segmen", "Posisi pelanggan baru (lingkaran dan tanda +)") + titik, width="stretch")
    legenda(STRATEGI)

with t4:
    semua = sorted(df.Segmen.unique())
    pilih = st.multiselect("Filter segmen", semua, default=semua)
    hasil = df[df.Segmen.isin(pilih)]
    st.dataframe(hasil, width="stretch", hide_index=True)
    st.download_button("Unduh CSV", hasil.to_csv(index=False), "hasil_segmentasi.csv", "text/csv")
