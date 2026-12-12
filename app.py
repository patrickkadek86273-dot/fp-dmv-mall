import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.stats import kruskal, chi2_contingency
from scipy.optimize import linear_sum_assignment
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

# Batas penamaan segmen (dibandingkan dengan PUSAT/rata-rata tiap cluster)
BATAS_INC, BATAS_SPD = 60, 50          # mendekati rata-rata seluruh pelanggan (60,6 k$ dan 50,2)
MID_INC, MID_SPD = (40, 70), (35, 65)  # rentang "Menengah": sekitar pusat data

def nama(inc, spd):
    if MID_INC[0] <= inc <= MID_INC[1] and MID_SPD[0] <= spd <= MID_SPD[1]:
        return "Menengah"
    return ("Pendapatan Tinggi" if inc > BATAS_INC else "Pendapatan Rendah") + ", " + ("Belanja Tinggi" if spd > BATAS_SPD else "Belanja Rendah")

def alasan(inc, spd):
    if nama(inc, spd) == "Menengah":
        return f"Pusat di sekitar tengah data: pendapatan {MID_INC[0]}–{MID_INC[1]} k$ dan skor {MID_SPD[0]}–{MID_SPD[1]}"
    return (f"Pendapatan {'>' if inc > BATAS_INC else '≤'} {BATAS_INC} k$ dan "
            f"skor {'>' if spd > BATAS_SPD else '≤'} {BATAS_SPD}")

def cocokkan(a, b, k):
    """Cocokkan label b ke label a secara satu-ke-satu (jumlah kesamaan maksimum)."""
    ct = pd.crosstab(a, b).reindex(index=range(k), columns=range(k), fill_value=0).values
    r, c = linear_sum_assignment(-ct)
    return {int(cc): int(rr) for rr, cc in zip(r, c)}

@st.cache_resource
def latih():
    df = pd.read_csv(Path(__file__).parent / "Mall_Customers.csv")
    sc = StandardScaler().fit(df[[INC, SPD]])
    X = sc.transform(df[[INC, SPD]])
    km = KMeans(5, n_init=25, random_state=42).fit(X)
    peta = {i: nama(*c) for i, c in enumerate(sc.inverse_transform(km.cluster_centers_))}
    df["Segmen"] = [peta[i] for i in km.labels_]
    hc = AgglomerativeClustering(5, linkage="ward").fit_predict(X)
    # samakan nama segmen hierarki dengan K-Means (pencocokan satu-ke-satu optimal)
    peta_hc = {h: peta[a] for h, a in cocokkan(km.labels_, hc, 5).items()}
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

XS = alt.Scale(domain=[10, 145], nice=False)   # data: 15–137 k$
YS = alt.Scale(domain=[0, 100], nice=False)    # data: 1–99

def scatter(data, kolom, judul):
    urut = sorted(data[kolom].unique())
    return alt.Chart(data).mark_point(filled=True, size=60, opacity=.85).encode(
        x=alt.X(INC, title="Pendapatan tahunan (k$)", scale=XS), y=alt.Y(SPD, title="Spending Score", scale=YS),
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
c4.metric("Rata-rata Spending Score", f"{df[SPD].mean():.1f}")

t0, t1, t2, t3, t4 = st.tabs(["Pengenalan", "Segmen", "Perbandingan Metode", "Prediksi Pelanggan Baru", "Data"])

with t0:
    st.subheader("Tentang aplikasi ini")
    st.write("Dashboard ini mengelompokkan 200 pelanggan mall ke dalam **5 segmen** berdasarkan "
             "**pendapatan tahunan** dan **Spending Score**, lalu memberi saran promosi untuk tiap segmen.")
    a, b, c = st.columns(3)
    a.markdown("**1. Segmen**\n\nPeta pelanggan, profil tiap segmen, dan saran strategi pemasaran.")
    b.markdown("**2. Perbandingan Metode**\n\nK-Means dan Agglomerative Hierarchical dibandingkan dengan tiga metrik evaluasi.")
    c.markdown("**3. Prediksi**\n\nMasukkan pendapatan dan Spending Score, aplikasi menunjukkan segmen pelanggan baru.")
    st.subheader("Alur analisis")
    st.markdown("`Data (200 pelanggan)` → `Preprocessing & standardisasi` → `Clustering (K-Means, Hierarchical)` "
                "→ `Evaluasi (Silhouette, DBI, CH)` → `Profil segmen` → `Rekomendasi promosi`")
    st.subheader("Cara membaca")
    st.markdown("- **Pendapatan** dalam ribu dolar per tahun.\n"
                "- **Spending Score** (1–100) adalah skor yang diberikan pihak mall berdasarkan perilaku dan pola pengeluaran pelanggan. "
                "Semakin tinggi skor, semakin tinggi indeks pengeluaran pelanggan menurut penilaian tersebut. "
                "Skor ini **bukan** frekuensi belanja dan **bukan** jumlah uang yang dibelanjakan, dan rumus pembentukannya tidak dijelaskan dalam dataset.\n"
                "- Strategi promosi adalah **rekomendasi** berdasarkan profil segmen, belum diuji efeknya.")
    st.subheader("Dasar penamaan segmen")
    st.markdown("Algoritma hanya memberi nomor cluster. Nama segmen diberikan oleh peneliti dengan membandingkan **pusat (rata-rata) tiap cluster** "
                "dengan batas berikut:\n"
                f"- **Pendapatan tinggi / rendah:** pusat cluster di atas / di bawah **{BATAS_INC} k\\$**, mendekati rata-rata seluruh pelanggan ({df[INC].mean():.1f} k\\$).\n"
                f"- **Belanja tinggi / rendah:** pusat cluster di atas / di bawah **{BATAS_SPD}** pada Spending Score, mendekati rata-rata seluruh pelanggan ({df[SPD].mean():.1f}).\n"
                f"- **Menengah:** pusat cluster berada di sekitar tengah data, yaitu pendapatan **{MID_INC[0]}–{MID_INC[1]} k\\$** dan skor **{MID_SPD[0]}–{MID_SPD[1]}**. "
                "Cluster seperti ini tidak layak disebut tinggi atau rendah karena nilainya mendekati rata-rata pada kedua variabel.")
    pusat = pd.DataFrame(sc.inverse_transform(km.cluster_centers_), columns=["Pusat pendapatan (k$)", "Pusat Spending Score"]).round(1)
    pusat.insert(0, "Segmen", [peta[i] for i in range(5)])
    pusat["Dasar penamaan"] = [alasan(a_, b_) for a_, b_ in sc.inverse_transform(km.cluster_centers_)]
    st.dataframe(pusat.sort_values("Segmen"), hide_index=True, width="stretch")
    jarak = min(min(abs(a_ - BATAS_INC), abs(b_ - BATAS_SPD)) for a_, b_ in sc.inverse_transform(km.cluster_centers_)
                if nama(a_, b_) != "Menengah")
    st.caption(f"Batas ini kami tetapkan sendiri. Namun pusat keempat cluster non-Menengah berjarak minimal {jarak:.0f} satuan dari batas, "
               "sehingga nama segmennya tidak berubah bila batas digeser sedikit.")
    st.subheader("Keterbatasan")
    st.markdown("- Data hanya **200 pelanggan** dengan sedikit variabel, sehingga belum tentu berlaku untuk mall lain.\n"
                "- Dataset tidak memuat riwayat promosi, sehingga **efektivitas strategi belum diuji**. Pengujian lanjutan dapat memakai A/B testing.\n"
                "- Prediksi pelanggan baru memakai K-Means (pusat cluster terdekat); Agglomerative tidak punya fungsi prediksi bawaan.")

with t1:
    st.altair_chart(scatter(df, "Segmen", "Segmen pelanggan (K-Means, k = 5)").interactive(), width="stretch")
    legenda(STRATEGI)
    st.caption("Belanja tinggi/rendah = Spending Score tinggi/rendah. Dasar penamaan segmen dijelaskan di tab Pengenalan.")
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
        pm = cocokkan(kmk.labels_, hck, k)
        d["Segmen_Hierarki"] = [f"Cluster {pm[h]+1}" for h in hck]
        a_col, b_col = "Segmen", "Segmen_Hierarki"
        st.caption("Untuk k selain 5, cluster tidak diberi nama segmen.")
    ek = ev[ev.k == k].set_index("Metode").round(3)
    st.subheader(f"K-Means vs Agglomerative Hierarchical (k = {k})")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Silhouette K-Means", ek.loc["K-Means", "Silhouette"], f"{ek.loc['K-Means','Silhouette']-ek.loc['Hierarchical (Ward)','Silhouette']:+.3f} vs Hierarki")
    m2.metric("Davies-Bouldin K-Means", ek.loc["K-Means", "Davies-Bouldin"])
    m3.metric("Calinski-Harabasz K-Means", ek.loc["K-Means", "Calinski-Harabasz"])
    ari_k = adjusted_rand_score(d[a_col], d[b_col])
    m4.metric("Kesamaan hasil (ARI)", f"{ari_k:.3f}", help="Adjusted Rand Index: kesesuaian dua pengelompokan setelah dikoreksi terhadap kesesuaian yang bisa terjadi secara kebetulan. 1 = identik, sekitar 0 = hanya kebetulan.")
    st.dataframe(ek.drop(columns="k"), width="stretch")
    st.caption("Silhouette dan Calinski-Harabasz: makin tinggi makin baik. Davies-Bouldin: makin rendah makin baik.")
    l, r = st.columns(2)
    with l:
        st.altair_chart(scatter(d, a_col, "K-Means"), width="stretch")
    with r:
        st.altair_chart(scatter(d, b_col, "Agglomerative Hierarchical (Ward)"), width="stretch")
    legenda(d[a_col].unique())
    beda = int((d[a_col] != d[b_col]).sum())
    pct = (200 - beda) / 200 * 100
    st.info(f"Dari 200 pelanggan, **{beda}** masuk cluster berbeda antara kedua metode, sehingga **{pct:.1f}%** pelanggan berada di cluster yang sama "
            "setelah cluster kedua metode dicocokkan satu-ke-satu.")
    st.caption(f"ARI ({ari_k:.3f}) dan persentase kesamaan ({pct:.1f}%) adalah dua ukuran berbeda, jadi angkanya tidak sama. "
               "Persentase kesamaan hanya menghitung proporsi pelanggan yang cluster-nya sama setelah label dicocokkan. "
               "ARI menghitung kesesuaian pasangan pelanggan dan sudah dikoreksi terhadap kesesuaian karena kebetulan, sehingga lebih ketat.")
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
    spd = st.slider("Spending Score", 1, 99, 50)
    label = km.predict(sc.transform(pd.DataFrame([[inc, spd]], columns=[INC, SPD])))[0]
    st.success(f"Segmen: **{peta[label]}**")
    st.write("Saran pemasaran:", STRATEGI[peta[label]])
    baru = pd.DataFrame({INC: [inc], SPD: [spd], "Label": ["Pelanggan baru"]})
    dasar = alt.Chart(baru).encode(x=alt.X(INC, scale=XS), y=alt.Y(SPD, scale=YS), tooltip=["Label", INC, SPD])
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
