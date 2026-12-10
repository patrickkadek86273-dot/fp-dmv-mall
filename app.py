import pandas as pd
import altair as alt
import streamlit as st
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

INC, SPD = "Annual Income (k$)", "Spending Score (1-100)"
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
    km = KMeans(5, n_init=25, random_state=42).fit(sc.transform(df[[INC, SPD]]))
    peta = {i: nama(*c) for i, c in enumerate(sc.inverse_transform(km.cluster_centers_))}
    df["Segmen"] = [peta[i] for i in km.labels_]
    return df, sc, km, peta

st.set_page_config(page_title="Segmentasi Pelanggan Mall", layout="wide")
df, sc, km, peta = latih()
st.title("Segmentasi Pelanggan Mall")
st.caption("K-Means (k = 5) berdasarkan pendapatan tahunan dan skor belanja")
t1, t2, t3 = st.tabs(["Segmen", "Prediksi Pelanggan Baru", "Data"])

with t1:
    chart = alt.Chart(df).mark_point(filled=True, size=80).encode(
        x=alt.X(INC, title="Pendapatan tahunan (k$)"), y=alt.Y(SPD, title="Skor belanja"),
        color=alt.Color("Segmen", scale=alt.Scale(range=["#2a78d6", "#eb6834", "#1baa7a", "#eda100", "#e87ba4"]),
                        legend=alt.Legend(orient="bottom", columns=2, labelLimit=300)),
        shape="Segmen", tooltip=["CustomerID", "Gender", "Age", INC, SPD, "Segmen"]).properties(height=480).interactive()
    st.altair_chart(chart, width="stretch")
    prof = df.groupby("Segmen").agg(Jumlah=("CustomerID", "size"), Usia=("Age", "mean"),
                                    Pendapatan=(INC, "mean"), Skor_Belanja=(SPD, "mean")).round(1)
    prof["Strategi"] = prof.index.map(STRATEGI)
    st.dataframe(prof, width="stretch")

with t2:
    inc = st.number_input("Pendapatan tahunan (k$)", 15, 137, 60)
    spd = st.slider("Skor belanja", 1, 99, 50)
    label = km.predict(sc.transform(pd.DataFrame([[inc, spd]], columns=[INC, SPD])))[0]
    st.success(f"Segmen: **{peta[label]}**")
    st.write("Saran pemasaran:", STRATEGI[peta[label]])

with t3:
    pilih = st.multiselect("Filter segmen", sorted(df.Segmen.unique()), default=sorted(df.Segmen.unique()))
    hasil = df[df.Segmen.isin(pilih)]
    st.dataframe(hasil, width="stretch", hide_index=True)
    st.download_button("Unduh CSV", hasil.to_csv(index=False), "hasil_segmentasi.csv", "text/csv")
