import streamlit as st
import pandas as pd
import joblib
from io import BytesIO
import plotly.express as px

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="TKA Recommendation System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# HIDE STREAMLIT
# ==========================================

hide_streamlit_style = """
<style>
#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}
</style>
"""

st.markdown(hide_streamlit_style, unsafe_allow_html=True)

# ==========================================
# LOAD CSS
# ==========================================

def load_css():
    with open("style.css") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css()

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load("model/random_forest.pkl")

    label_encoder = joblib.load("model/label_encoder.pkl")

    bidang_encoder = joblib.load("model/bidang_encoder.pkl")

    return model, label_encoder, bidang_encoder


model, label_encoder, bidang_encoder = load_model()


# ==========================================
# HEADER
# ==========================================

from PIL import Image

img = Image.open("assets/logo.png")

col1, col2 = st.columns([1, 6])

with col1:
    st.image(img, width=120)

with col2:
    st.markdown("""
    <div class="title">
    🎓 Sistem Rekomendasi Mata Pelajaran Pilihan TKA
    </div>

    <div class="subtitle">
    Sistem rekomendasi berbasis <b>Random Forest</b> untuk membantu guru menentukan
    kombinasi mata pelajaran pilihan berdasarkan hasil Uji Coba Tes Kemampuan Akademik siswa.
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# UPLOAD CARD
# ==========================================

st.markdown("""
<div class="upload-card">

<h1>📂 Upload Dataset</h1>

<p>
Upload file Excel (.xlsx) yang berisi data nilai Tes Kemampuan Akademik siswa.
Sistem akan memproses data menggunakan model Random Forest dan menghasilkan
rekomendasi kombinasi mata pelajaran pilihan secara otomatis.
</p>

</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "📂 Pilih File Excel",
    type=["xlsx"]
)

if uploaded_file is None:

    st.info("""
👋 **Selamat Datang**

Silakan upload file Excel (.xlsx) yang berisi data nilai siswa untuk memulai proses rekomendasi mata pelajaran pilihan.
""")

# ==========================================
# JIKA BELUM ADA FILE
# ==========================================

if uploaded_file is None:

    dataset = "-"
    prediction = "0"
    status = "Ready"

# ==========================================
# JIKA SUDAH ADA FILE
# ==========================================

else:

    df = pd.read_excel(uploaded_file)
    st.session_state["df"] = df

    FEATURE_COLUMNS = [
        "Matematika Tingkat Lanjut",
        "Fisika",
        "Kimia",
        "Biologi",
        "Ekonomi",
        "Sosiologi",
        "Geografi",
        "Sejarah",
        "Antropologi",
        "Pendidikan Pancasila dan Kewarganegaraan (PPKn)",
        "Bahasa Indonesia Tingkat Lanjut",
        "Bahasa Inggris Tingkat Lanjut",
        "Bahasa Arab",
        "Bahasa Jepang",
        "Bahasa Jerman",
        "Bahasa Prancis",
        "Bahasa Korea",
        "Bahasa Mandarin",
        "Produk/Projek Kreatif dan Kewirausahaan",
        "Bidang Studi Yang Dituju"
    ]

    missing = [
        col for col in FEATURE_COLUMNS
        if col not in df.columns
    ]

    if missing:

        st.error("❌ Struktur file Excel tidak sesuai.")

        st.write("Kolom yang belum ada:")

        for item in missing:
            st.write(f"- {item}")

        st.stop()

    st.session_state["df"] = df

    dataset = len(df)
    prediction = "-"
    status = "Dataset Ready"

# ==========================================
# DASHBOARD CARD
# ==========================================

st.write("")

col1, col2, col3 = st.columns(3)

cards = [
    ("📂", dataset, "Dataset"),
    ("🤖", prediction, "Prediction"),
    ("⚡", status, "Status"),
]

for col, (icon, value, title) in zip([col1, col2, col3], cards):
    with col:
        st.markdown(
            f"""
<div class="dashboard-card">
    <div style="font-size:55px;">{icon}</div>
    <div class="big-number">{value}</div>
    <div class="card-title">{title}</div>
</div>
""",
            unsafe_allow_html=True,
        )

# ==========================================
# PREVIEW DATASET
# ==========================================

if uploaded_file is not None:

    st.write("")
    st.write("")

    st.markdown("""
    <div class="title" style="font-size:28px;">
    📊 Preview Dataset
    </div>
    """,unsafe_allow_html=True)

    c1,c2,c3 = st.columns(3)

    with c1:

        st.metric(
            "Jumlah Data",
            len(df)
        )

    with c2:

        st.metric(
            "Jumlah Kolom",
            len(df.columns)
        )

    with c3:

        numeric = df.select_dtypes(include="number")

        if len(numeric.columns)>0:

            rata = numeric.mean().mean()

            st.metric(
                "Rata-rata Nilai",
                f"{rata:.2f}"
            )

        else:

            st.metric(
                "Rata-rata",
                "-"
            )

    st.write("")

    st.dataframe(
        df,
        use_container_width=True,
        height=450
    )

    # ==========================================
# PREDICTION
# ==========================================

st.write("")
st.write("")

st.markdown("""
<div class="title" style="font-size:28px;">
🤖 Generate Recommendation
</div>
""", unsafe_allow_html=True)

if uploaded_file is not None and st.button("Generate Recommendation"):

    progress = st.progress(
    0,
    text="Memulai proses..."
)

    status = st.empty()

    for i in range(100):

        progress.progress(
    i+1,
    text=f"Progress {i+1}%"
)

        if i < 30:
            status.info("Memuat model Random Forest...")

        elif i < 70:
            status.info("Melakukan prediksi...")

        else:
            status.info("Menyusun hasil rekomendasi...")

    X = df[FEATURE_COLUMNS].copy()

    X["Bidang Studi Yang Dituju"] = bidang_encoder.transform(
        X["Bidang Studi Yang Dituju"]
    )

    pred = model.predict(X)

    hasil = label_encoder.inverse_transform(pred)

    hasil_df = df.copy()

    hasil_df["Hasil Rekomendasi"] = hasil

    st.session_state["hasil"] = hasil_df

    progress.empty()

    status.success("✅ Prediksi berhasil dilakukan.")

 # ==========================================
# HASIL PREDIKSI
# ==========================================

if "hasil" in st.session_state:

    hasil_df = st.session_state["hasil"]

    st.write("")
    st.markdown("""
    <div class="title" style="font-size:28px;">
    📋 Hasil Prediksi Rekomendasi
    </div>
    """, unsafe_allow_html=True)

    # ===============================
    # RINGKASAN
    # ===============================

    total_siswa = len(hasil_df)

    total_rekomendasi = hasil_df["Hasil Rekomendasi"].nunique()

    top = hasil_df["Hasil Rekomendasi"].value_counts()

    rekomendasi_terbanyak = top.index[0]

    jumlah_terbanyak = top.iloc[0]

    c1,c2,c3,c4 = st.columns(4)

    with c1:
        st.metric(
            "👨‍🎓 Total Siswa",
            total_siswa
        )

    with c2:
        st.metric(
            "📚 Kombinasi",
            total_rekomendasi
        )

    with c3:
        st.metric(
            "🏆 Terbanyak",
            jumlah_terbanyak
        )

    with c4:
        st.metric(
            "⚡ Top",
            rekomendasi_terbanyak
        )

    st.write("")

    # ===============================
    # CHART
    # ===============================

    kiri, kanan = st.columns([2,1])

    with kiri:

        fig = px.pie(

            hasil_df,

            names="Hasil Rekomendasi",

            hole=0.65,

            title="Distribusi Rekomendasi"

        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        fig.update_layout(

            height=500,

            legend_title="",

            margin=dict(
                l=20,
                r=20,
                t=60,
                b=20
            )

        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with kanan:

        st.subheader("🏅 Top Recommendation")

        top_df = top.reset_index()

        top_df.columns = [
            "Rekomendasi",
            "Jumlah"
        ]

        st.dataframe(

            top_df,

            use_container_width=True,

            height=500

        )

    st.write("")

    st.info(f"""
    ✅ Sebanyak **{total_siswa} siswa** berhasil diproses.

    📚 Sistem menghasilkan **{total_rekomendasi} kombinasi rekomendasi**.

    🏆 Kombinasi yang paling banyak muncul adalah **{rekomendasi_terbanyak}**
    sebanyak **{jumlah_terbanyak} siswa**.
    """)

    st.write("")

    st.subheader("📄 Detail Hasil Prediksi")

    st.dataframe(

        hasil_df,

        use_container_width=True,

        height=500

    )

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        hasil_df.to_excel(
            writer,
            index=False
        )

    st.download_button(

        "📥 Download Hasil Prediksi",

        data=output.getvalue(),

        file_name="hasil_prediksi.xlsx",

        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",

        use_container_width=True

    )
with st.sidebar:

    from PIL import Image

    img = Image.open("assets/logo.png")
    st.image(img, width=120)

    st.title("Tentang")

    st.write("""
Sistem ini dibangun menggunakan algoritma Random Forest.

Model digunakan untuk memberikan rekomendasi kombinasi mata pelajaran pilihan Tes Kemampuan Akademik berdasarkan nilai akademik siswa dan bidang studi yang dituju.
""")

    st.divider()

    st.write("Versi Sistem")

    st.success("Version 2.0")

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""

<div style="text-align:center;padding:15px;">

<b>M RAFLY GUSMANSYAH</b>

<br>

DIBUAT UNTUK SKRIPSI

<br><br>

© 2026

</div>

""",unsafe_allow_html=True)