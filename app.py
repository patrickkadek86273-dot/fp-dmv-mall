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

# Tema grafik sendiri: teks gelap di atas dinding krem, apa pun tema browser (terang/gelap)
alt.themes.register("deck", lambda: {"config": {
    "background": "rgba(0,0,0,0)", "view": {"stroke": "transparent"},
    "axis": {"labelColor": "#211a14", "titleColor": "#211a14", "gridColor": "rgba(33,26,20,.12)",
             "domainColor": "rgba(33,26,20,.45)", "tickColor": "rgba(33,26,20,.45)"},
    "title": {"color": "#211a14"},
    "legend": {"labelColor": "#211a14", "titleColor": "#211a14"}}})
alt.themes.enable("deck")

def grafik(chart, **kw):
    return st.altair_chart(chart, theme=None, **kw)
WARNA = ["#c2263b", "#1f7a8c", "#b48a3e", "#3f7d4e", "#6b4e9b", "#d9703a", "#5b6470"]   # palet deck: merah, teal, kuningan, hijau, ungu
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

st.set_page_config(page_title="Peta Segmen dan Rekomendasi Promosi Pelanggan Mall", page_icon="🛹", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo+Black&family=Inter:wght@400;500;600;700&display=swap');
:root {--ink:#211a14; --wall:#f4efe6; --line:rgba(33,26,20,.14); --red:#c2263b; --brass:#b48a3e;}
html, body, [class*="css"], .stMarkdown, button, input, label {font-family:Inter,'Helvetica Neue',Arial,system-ui,sans-serif;}
h1, h2, h3 {font-family:'Archivo Black','Arial Black','Helvetica Neue',Arial,sans-serif !important; letter-spacing:-.01em; font-weight:400 !important;}
h3 {text-transform:uppercase; font-size:1.25rem !important; letter-spacing:.02em;}
.stApp {background:linear-gradient(180deg,rgba(60,20,20,.07),transparent 140px), var(--wall);}
.block-container {max-width:1200px; padding-top:1.6rem;}
header[data-testid="stHeader"] {background:transparent;}

/* hero: wordmark di dinding plester + deretan deck */
.hero {position:relative; overflow:hidden; border-radius:28px; padding:34px 40px 30px; margin-bottom:20px;
       background:linear-gradient(90deg,rgba(60,20,20,.08),rgba(255,255,255,.35) 30%,rgba(255,255,255,.25) 70%,rgba(60,20,20,.06)), #efe7dc;
       box-shadow:inset 0 0 0 1px var(--line), 0 30px 60px -36px rgba(60,15,15,.35);}
.eyebrow {font-size:11px; font-weight:700; letter-spacing:.22em; text-transform:uppercase; color:var(--red);}
.hero h1 {font-size:clamp(2rem,5vw,3.6rem); line-height:.98; margin:.35rem 0 .2rem; padding:0; text-transform:uppercase; max-width:70%;}
.hero h1 em {font-style:normal; color:var(--red);}
.hero p {max-width:56%; margin:.6rem 0 0; color:rgba(33,26,20,.72); font-size:.98rem;}
.rack {position:absolute; right:34px; top:18px; bottom:18px; display:flex; gap:14px; align-items:center;}
.deck {display:inline-block; width:22px; height:128px; border-radius:11px / 16px; background:var(--c);
       box-shadow:inset 0 0 0 2px rgba(255,255,255,.22), 3px 9px 10px rgba(50,12,14,.28);
       transform:rotate(var(--r,0deg)); position:relative; flex:none;}
.deck::before, .deck::after {content:""; position:absolute; left:3px; right:3px; height:9px; border-radius:3px;
       background:linear-gradient(90deg,#b9b9bd,#f1f1f3 50%,#9d9da2);}
.deck::before {top:20%;} .deck::after {bottom:20%;}
.deck.mini {width:12px; height:46px; border-radius:6px / 9px; float:right; margin:0 0 6px 10px;}
.deck.mini::before, .deck.mini::after {height:5px; left:2px; right:2px;}

/* kartu metrik */
[data-testid="stMetric"] {border-radius:18px; padding:16px 20px; background:rgba(255,255,255,.55);
       -webkit-backdrop-filter:blur(14px); backdrop-filter:blur(14px); box-shadow:inset 0 0 0 1px var(--line);}
[data-testid="stMetricLabel"] p {font-size:11px !important; font-weight:700; letter-spacing:.18em; text-transform:uppercase; opacity:.7;}
[data-testid="stMetricValue"] {font-family:'Archivo Black','Arial Black',sans-serif; font-weight:400;}

/* nav pil kaca buram */
[role="tablist"] {gap:8px; border-bottom:none !important; flex-wrap:wrap;}
[role="tab"] {border-radius:999px !important; padding:9px 20px !important; height:auto !important; white-space:nowrap;
       background:rgba(255,255,255,.55); box-shadow:inset 0 0 0 1px var(--line); border-bottom:none !important;}
[role="tab"] p {font-size:11px; font-weight:700; letter-spacing:.18em; text-transform:uppercase;}
[role="tab"][aria-selected="true"] {background:var(--ink) !important;}
[role="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] p {color:#f4efe6 !important;}
[role="tab"]::before, [role="tab"]::after, [role="tablist"]::before, [role="tablist"]::after,
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"], [data-testid="stTabHighlight"] {display:none !important;}

/* kartu spesifikasi (frosted) */
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:20px !important; background:rgba(255,255,255,.55);
       -webkit-backdrop-filter:blur(18px) saturate(1.15); backdrop-filter:blur(18px) saturate(1.15);
       box-shadow:0 30px 60px -34px rgba(60,15,15,.35); transition:transform .25s ease;}
[data-testid="stVerticalBlockBorderWrapper"]:hover {transform:translateY(-3px);}
.stButton>button, .stDownloadButton>button {border-radius:999px; padding:.5rem 1.3rem; background:var(--ink); color:var(--wall);
       border:none; font-size:11px; font-weight:700; letter-spacing:.18em; text-transform:uppercase;}
.stButton>button:hover, .stDownloadButton>button:hover {background:var(--red); color:#fff;}
[data-testid="stAlert"], [data-testid="stDataFrame"], [data-testid="stExpander"] {border-radius:16px;}

/* papan split-flap untuk hasil prediksi */
.board {display:flex; flex-wrap:wrap; gap:5px; align-items:center; padding:18px 22px; border-radius:16px; margin:8px 0 14px;
        background:#1b1a1a; box-shadow:0 0 0 2px var(--brass), 0 24px 50px -22px rgba(30,10,10,.55);}
.board .lbl {width:100%; font-size:10px; font-weight:700; letter-spacing:.24em; text-transform:uppercase; color:#b9b0a0; margin-bottom:6px;}
.flap {display:inline-flex; align-items:center; justify-content:center; width:26px; height:38px; border-radius:5px;
       background:linear-gradient(180deg,#3d3a3a 0%,#2a2828 49%,#121111 51%,#1e1c1c 100%); color:#f2d595;
       font-family:'Archivo Black','Arial Black',sans-serif; font-size:19px; box-shadow:0 2px 4px rgba(0,0,0,.4);
       animation:flip .5s ease both; animation-delay:calc(var(--i)*22ms);}
.flap.sp {background:none; box-shadow:none; width:12px; animation:none;}
@keyframes flip {from {transform:rotateX(90deg); opacity:0;} to {transform:rotateX(0); opacity:1;}}

/* paksa teks gelap agar terbaca walau browser memakai mode gelap atau config.toml tidak terbaca */
.stApp, .stApp [data-testid="stMarkdownContainer"] :is(p, li, strong, em, h1, h2, h3, h4, span, a),
.stApp [data-testid="stHeading"] *, .stApp [data-testid="stCaptionContainer"] *,
.stApp [data-testid="stMetricLabel"] *, .stApp [data-testid="stMetricValue"] *,
.stApp [data-testid="stWidgetLabel"] *, .stApp [data-testid="stSlider"] *, .stApp [data-testid="stExpander"] summary *,
.stApp [role="tab"] p, .stApp [data-testid="stText"] {color:var(--ink) !important;}
.stApp .hero h1 em, .stApp .eyebrow {color:var(--red) !important;}
.stApp .hero p {color:rgba(33,26,20,.72) !important;}
.stApp .board .flap {color:#f2d595 !important;}
.stApp .board .lbl {color:#b9b0a0 !important;}
.stApp [role="tab"][aria-selected="true"] p {color:#f4efe6 !important;}
.stApp [data-testid="stMetricDelta"], .stApp [data-testid="stMetricDelta"] * {background:transparent !important; color:#1f7a45 !important;}
.stApp code {background:#211a14 !important; color:#f4efe6 !important;}
.stApp [data-testid="stSlider"] [role="slider"] {background:var(--red) !important;}
@media (max-width:900px) {.rack {display:none;} .hero h1, .hero p {max-width:100%;} .flap {width:22px; height:32px; font-size:16px;}}
@media (prefers-reduced-motion:reduce) {.flap {animation:none;} [data-testid="stVerticalBlockBorderWrapper"] {transition:none;}
  [data-testid="stVerticalBlockBorderWrapper"]:hover {transform:none;}}

/* ================= PERCANTIK TAMPILAN ================= */
html {scroll-behavior:smooth;}
::selection {background:var(--red); color:#fff;}
.stApp {background:
    radial-gradient(900px 420px at 10% -6%, rgba(194,38,59,.11), transparent 62%),
    radial-gradient(800px 380px at 96% 0%, rgba(31,122,140,.11), transparent 60%),
    linear-gradient(180deg,rgba(60,20,20,.07),transparent 140px), var(--wall);}
.stApp ::-webkit-scrollbar {width:10px; height:10px;}
.stApp ::-webkit-scrollbar-thumb {background:rgba(33,26,20,.25); border-radius:99px;}
.stApp ::-webkit-scrollbar-thumb:hover {background:rgba(194,38,59,.7);}

/* judul bagian: garis merah pendek sebagai penanda */
.stApp h3::after {content:""; display:block; width:40px; height:4px; border-radius:99px; background:var(--red); margin-top:.45rem;}

/* kartu metrik dan kartu segmen: terangkat saat disentuh */
[data-testid="stMetric"] {transition:transform .3s ease, box-shadow .3s ease;}
[data-testid="stMetric"]:hover {transform:translateY(-3px);
    box-shadow:inset 0 0 0 1px var(--line), 0 20px 34px -22px rgba(60,15,15,.5);}
[data-testid="stVerticalBlockBorderWrapper"] {transition:transform .3s ease, box-shadow .3s ease;}
[data-testid="stVerticalBlockBorderWrapper"]:hover {box-shadow:0 36px 64px -30px rgba(60,15,15,.5);}

/* navigasi tab */
[role="tab"] {transition:background-color .25s ease, box-shadow .25s ease, transform .25s ease;}
[role="tab"]:hover {transform:translateY(-1px); background:rgba(255,255,255,.9);}
[role="tab"][aria-selected="true"]:hover {background:var(--ink) !important;}

/* komponen lain */
[data-testid="stAlert"], [data-testid="stAlertContainer"] {background:rgba(255,255,255,.62) !important;}
[data-testid="stAlert"] {box-shadow:inset 4px 0 0 var(--red), inset 0 0 0 1px var(--line);}
[data-testid="stDataFrame"] {box-shadow:inset 0 0 0 1px var(--line); overflow:hidden;}
[data-testid="stExpander"] {background:rgba(255,255,255,.5); box-shadow:inset 0 0 0 1px var(--line);}
.stApp [data-testid="stNumberInput"] input:focus, .stApp [data-baseweb="select"]:focus-within {
    box-shadow:0 0 0 2px var(--red) !important;}

/* ================= EFEK FADE ================= */
@keyframes pudar {from {opacity:0; transform:translateY(12px);} to {opacity:1; transform:none;}}
@keyframes naik  {from {opacity:0; transform:translateY(26px);} to {opacity:1; transform:none;}}
@keyframes terbit {from {opacity:0; transform:translateY(46px) rotate(var(--r,0deg));}
                   to   {opacity:1; transform:translateY(0) rotate(var(--r,0deg));}}

/* 1) pindah menu: isi tab yang baru dibuka muncul perlahan */
[role="tabpanel"]:not([hidden]) {animation:pudar .5s cubic-bezier(.22,.61,.36,1) backwards;}

/* 2) saat halaman dibuka: judul pudar masuk, deck di rak naik satu per satu */
.hero .eyebrow, .hero h1, .hero p {animation:pudar .7s ease backwards;}
.hero h1 {animation-delay:.08s;} .hero p {animation-delay:.16s;}
.rack .deck {animation:terbit .85s cubic-bezier(.2,.8,.2,1) backwards; transition:transform .3s ease;}
.rack .deck:nth-child(1) {animation-delay:.10s;} .rack .deck:nth-child(2) {animation-delay:.18s;}
.rack .deck:nth-child(3) {animation-delay:.26s;} .rack .deck:nth-child(4) {animation-delay:.34s;}
.rack .deck:nth-child(5) {animation-delay:.42s;}
.rack .deck:hover {transform:translateY(-8px) rotate(var(--r,0deg));}

/* 3) saat di-scroll: tiap elemen pudar masuk ketika muncul di layar
      (Chrome, Edge, Safari terbaru; browser lain menampilkan konten biasa) */
@supports (animation-timeline: view()) {
  [data-testid="stElementContainer"]:not([data-testid="stHorizontalBlock"] *):not(:has([data-testid="stTabs"])),
  [data-testid="stHorizontalBlock"]:not([data-testid="stHorizontalBlock"] *) {
    animation:naik linear backwards; animation-timeline:view(); animation-range:entry 0% entry 35%;}
}

@media (prefers-reduced-motion:reduce) {
  html {scroll-behavior:auto;}
  [role="tabpanel"], .hero .eyebrow, .hero h1, .hero p, .rack .deck,
  [data-testid="stElementContainer"], [data-testid="stHorizontalBlock"] {animation:none !important;}
  [data-testid="stMetric"]:hover, [role="tab"]:hover, .rack .deck:hover {transform:none;}
}

/* judul lebih panjang: ukuran disesuaikan agar muat 2-3 baris */
.hero h1 {font-size:clamp(1.7rem,3.6vw,2.7rem); line-height:1.04;}

/* ===== menu tab: teks "berputar" naik saat disentuh ===== */
[role="tab"] {padding:0 22px !important; height:38px !important; overflow:hidden;}
[role="tab"] p {margin:0 !important; line-height:38px !important; height:38px;
    text-shadow:0 38px 0 var(--red); transition:transform .38s cubic-bezier(.65,0,.35,1);}
[role="tab"][aria-selected="true"] p {text-shadow:0 38px 0 #f4efe6;}
[role="tab"]:hover p {transform:translateY(-38px);}

/* ===== teks berjalan nama segmen ===== */
.marquee {overflow:hidden; border-radius:999px; margin:0 0 18px; padding:12px 0;
    background:rgba(255,255,255,.55); box-shadow:inset 0 0 0 1px var(--line);
    -webkit-mask-image:linear-gradient(90deg,transparent,#000 7%,#000 93%,transparent);
    mask-image:linear-gradient(90deg,transparent,#000 7%,#000 93%,transparent);}
.mq-track {display:flex; width:max-content; animation:jalan 40s linear infinite;}
.marquee:hover .mq-track {animation-play-state:paused;}
.mq-item {display:inline-flex; align-items:center; gap:12px; padding:0 30px; white-space:nowrap;
    font-size:11px; font-weight:700; letter-spacing:.18em; text-transform:uppercase;}
.mq-dot {display:inline-block; width:10px; height:22px; border-radius:5px / 8px; font-style:normal;
    box-shadow:inset 0 0 0 1.5px rgba(255,255,255,.3);}
@keyframes jalan {to {transform:translateX(-50%);}}
@media (prefers-reduced-motion:reduce) {
  .mq-track {animation:none;}
  [role="tab"] p {transition:none;} [role="tab"]:hover p {transform:none;}
}
</style>""", unsafe_allow_html=True)
df, sc, km, peta, X, ev, ari = latih()

_tilt = ["-9deg", "5deg", "-3deg", "8deg", "-6deg"]
_rack = "".join(f'<span class="deck" style="--c:{w};--r:{t}"></span>' for w, t in zip(WARNA, _tilt))
st.markdown(f'''<div class="hero"><div class="eyebrow">Final Project · Data Mining dan Visualisasi</div>
<h1>Peta <em>Segmen</em> dan Rekomendasi Promosi Pelanggan Mall</h1>
<p>K-Means vs Agglomerative Hierarchical Clustering. Setiap deck di rak mewakili satu segmen pelanggan.</p>
<div class="rack">{_rack}</div></div>''', unsafe_allow_html=True)

# teks berjalan: nama kelima segmen (urutan dan warna sama dengan grafik)
_mq_half = "".join(f'<span class="mq-item"><i class="mq-dot" style="background:{w}"></i>{n}</span>'
                   for w, n in zip(WARNA, sorted(STRATEGI))) * 2
st.markdown(f'<div class="marquee" aria-hidden="true"><div class="mq-track">{_mq_half}{_mq_half}</div></div>',
            unsafe_allow_html=True)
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
    grafik(scatter(df, "Segmen", "Segmen pelanggan (K-Means, k = 5)").interactive(), width="stretch")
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
                st.markdown(f"<span class='deck mini' style='--c:{w}'></span><span style='color:{w}'>●</span> **{n}**", unsafe_allow_html=True)
                st.caption(f"{int(p.Jumlah)} pelanggan ({p.Persen}%) · usia {p.Usia} th · pendapatan {p.Pendapatan} k$ · skor {p.Skor_Belanja}")
                st.write(STRATEGI[n])
    st.subheader("Profil usia dan gender")
    pa, pb = st.columns(2)
    with pa:
        grafik(alt.Chart(df).mark_boxplot(size=26).encode(
            y=alt.Y("Segmen:N", title=None, sort=nama_urut, axis=alt.Axis(labelLimit=260)),
            x=alt.X("Age:Q", title="Usia"),
            color=alt.Color("Segmen:N", scale=alt.Scale(domain=nama_urut, range=WARNA[:5]), legend=None)
        ).properties(title="Sebaran usia per segmen", height=300), width="stretch")
    with pb:
        g = df.groupby(["Segmen", "Gender"]).size().reset_index(name="n")
        g["Persen"] = g.n / g.groupby("Segmen").n.transform("sum") * 100
        grafik(alt.Chart(g).mark_bar().encode(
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
        grafik(scatter(d, a_col, "K-Means"), width="stretch")
    with r:
        grafik(scatter(d, b_col, "Agglomerative Hierarchical (Ward)"), width="stretch")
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
        grafik(alt.Chart(ev).mark_line(point=True).encode(
            x=alt.X("k:O", title="Jumlah cluster (k)"), y=alt.Y("Silhouette:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("Metode:N", scale=alt.Scale(domain=["K-Means", "Hierarchical (Ward)"], range=WARNA[:2])),
            tooltip=["Metode", "k", alt.Tooltip("Silhouette:Q", format=".3f")]).properties(
            title="Silhouette tiap jumlah cluster", height=320), width="stretch")
    with g2:
        ik = pd.DataFrame({"k": range(2, 11), "Inertia": [KMeans(i, n_init=25, random_state=42).fit(X).inertia_ for i in range(2, 11)]})
        grafik(alt.Chart(ik).mark_line(point=True, color=WARNA[0]).encode(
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
    _txt = f"{peta[label]}".upper()
    _cells = "".join('<span class="flap sp"></span>' if ch == " " else f'<span class="flap" style="--i:{i}">{ch}</span>'
                     for i, ch in enumerate(_txt))
    st.markdown(f'<div class="board" role="status" aria-label="Segmen: {peta[label]}"><div class="lbl">Segmen pelanggan baru</div>{_cells}</div>',
                unsafe_allow_html=True)
    st.write("Saran pemasaran:", STRATEGI[peta[label]])
    baru = pd.DataFrame({INC: [inc], SPD: [spd], "Label": ["Pelanggan baru"]})
    dasar = alt.Chart(baru).encode(x=alt.X(INC, scale=XS), y=alt.Y(SPD, scale=YS), tooltip=["Label", INC, SPD])
    titik = (dasar.mark_point(shape="circle", size=1400, strokeWidth=3, color="#111", filled=False)
             + dasar.mark_point(shape="cross", size=500, strokeWidth=4, color="#111"))
    grafik(scatter(df, "Segmen", "Posisi pelanggan baru (lingkaran dan tanda +)") + titik, width="stretch")
    legenda(STRATEGI)

with t4:
    semua = sorted(df.Segmen.unique())
    pilih = st.multiselect("Filter segmen", semua, default=semua)
    hasil = df[df.Segmen.isin(pilih)]
    st.dataframe(hasil, width="stretch", hide_index=True)
    st.download_button("Unduh CSV", hasil.to_csv(index=False), "hasil_segmentasi.csv", "text/csv")
