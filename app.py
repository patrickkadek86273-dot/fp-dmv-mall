import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)

INC, SPD = "Annual Income (k$)", "Spending Score (1-100)"
WARNA = ["#2a78d6", "#eb6834", "#1baa7a", "#eda100", "#e87ba4"]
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

def legenda():
    st.markdown(" &nbsp; ".join(f"<span style='color:{w}'>●</span> {n}" for w, n in zip(WARNA, sorted(STRATEGI))),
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

with t1:
    st.altair_chart(scatter(df, "Segmen", "Segmen pelanggan (K-Means, k = 5)").interactive(), width="stretch")
    legenda()
    prof = df.groupby("Segmen").agg(Jumlah=("CustomerID", "size"), Usia=("Age", "mean"),
                                    Pendapatan=(INC, "mean"), Skor_Belanja=(SPD, "mean")).round(1)
    prof["Persen"] = (prof.Jumlah / len(df) * 100).round(1)
    prof["Strategi"] = prof.index.map(STRATEGI)
    st.dataframe(prof, width="stretch")

with t2:
    st.subheader("K-Means vs Agglomerative Hierarchical (k = 5)")
    e5 = ev[ev.k == 5].set_index("Metode").round(3)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Silhouette K-Means", e5.loc["K-Means", "Silhouette"], f"{e5.loc['K-Means','Silhouette']-e5.loc['Hierarchical (Ward)','Silhouette']:+.3f} vs Hierarki")
    m2.metric("Davies-Bouldin K-Means", e5.loc["K-Means", "Davies-Bouldin"])
    m3.metric("Calinski-Harabasz K-Means", e5.loc["K-Means", "Calinski-Harabasz"])
    m4.metric("Kesamaan hasil (ARI)", f"{ari:.3f}")
    st.dataframe(e5.drop(columns="k"), width="stretch")
    st.caption("Silhouette dan Calinski-Harabasz: makin tinggi makin baik. Davies-Bouldin: makin rendah makin baik. "
               "Selisih kedua metode sangat tipis.")
    l, r = st.columns(2)
    with l:
        st.altair_chart(scatter(df, "Segmen", "K-Means"), width="stretch")
    with r:
        st.altair_chart(scatter(df, "Segmen_Hierarki", "Agglomerative Hierarchical (Ward)"), width="stretch")
    legenda()
    beda = int((df.Segmen != df.Segmen_Hierarki).sum())
    st.info(f"Dari 200 pelanggan, **{beda}** masuk segmen berbeda antara kedua metode ({(200-beda)/200*100:.1f}% sama).")
    g1, g2 = st.columns(2)
    with g1:
        st.altair_chart(alt.Chart(ev).mark_line(point=True).encode(
            x=alt.X("k:O", title="Jumlah cluster (k)"), y=alt.Y("Silhouette:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("Metode:N", scale=alt.Scale(domain=["K-Means", "Hierarchical (Ward)"], range=WARNA[:2])),
            tooltip=["Metode", "k", alt.Tooltip("Silhouette:Q", format=".3f")]).properties(
            title="Silhouette tiap jumlah cluster", height=320), width="stretch")
    with g2:
        ik = ev[ev.Metode == "K-Means"].merge(
            pd.DataFrame({"k": range(2, 11), "Inertia": [KMeans(k, n_init=25, random_state=42).fit(X).inertia_ for k in range(2, 11)]}), on="k")
        st.altair_chart(alt.Chart(ik).mark_line(point=True, color=WARNA[0]).encode(
            x=alt.X("k:O", title="Jumlah cluster (k)"), y=alt.Y("Inertia:Q"),
            tooltip=["k", alt.Tooltip("Inertia:Q", format=".1f")]).properties(
            title="Elbow K-Means", height=320), width="stretch")
    st.markdown("**Dendrogram (Ward)**")
    fig, ax = plt.subplots(figsize=(11, 3.2))
    dendrogram(linkage(X, "ward"), no_labels=True, ax=ax, color_threshold=0, above_threshold_color="#7a8794")
    ax.set_ylabel("Jarak"); ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)

with t3:
    inc = st.number_input("Pendapatan tahunan (k$)", 15, 137, 60)
    spd = st.slider("Skor belanja", 1, 99, 50)
    label = km.predict(sc.transform(pd.DataFrame([[inc, spd]], columns=[INC, SPD])))[0]
    st.success(f"Segmen: **{peta[label]}**")
    st.write("Saran pemasaran:", STRATEGI[peta[label]])

with t4:
    semua = sorted(df.Segmen.unique())
    pilih = st.multiselect("Filter segmen", semua, default=semua)
    hasil = df[df.Segmen.isin(pilih)]
    st.dataframe(hasil, width="stretch", hide_index=True)
    st.download_button("Unduh CSV", hasil.to_csv(index=False), "hasil_segmentasi.csv", "text/csv")
