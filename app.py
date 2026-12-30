import streamlit as st
import numpy as np
import pandas as pd

# Konfigurasi halaman web
st.set_page_config(
    page_title="SineMatriks - Rekomendasi Film",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# CUSTOM CSS UNTUK TAMPILAN MODERN
# ==========================================================
st.markdown("""
<style>
    /* Header utama dengan gradasi */
    .hero-box {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 50%, #EC4899 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(79, 70, 229, 0.25);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1rem;
        opacity: 0.92;
        margin-top: 0.4rem;
    }
    /* Kartu rekomendasi film */
    .movie-card {
        background: linear-gradient(145deg, #1E293B, #0F172A);
        border: 1px solid #334155;
        border-left: 5px solid #8B5CF6;
        padding: 1rem 1.2rem;
        border-radius: 12px;
        margin-bottom: 0.8rem;
        color: #F8FAFC;
    }
    .movie-card-top {
        border-left: 5px solid #F59E0B;
        background: linear-gradient(145deg, #1E293B, #172554);
    }
    .movie-rank {
        font-size: 0.8rem;
        font-weight: 700;
        color: #A78BFA;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .movie-title {
        font-size: 1.15rem;
        font-weight: 700;
        margin: 0.2rem 0;
    }
    .movie-meta {
        font-size: 0.9rem;
        color: #CBD5E1;
    }
    .score-badge {
        display: inline-block;
        background: #4F46E5;
        color: white;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# DATA AWAL: MATRIKS RATING R (5 Pengguna x 6 Film Indonesia)
# ==========================================================
users = ["U1 (Raka)", "U2 (Dina)", "U3 (Salsa)", "U4 (Bima)", "U5 (Tegar)"]
movies = [
    "F1: Agak Laen",
    "F2: Laskar Pelangi",
    "F3: 13 Bom di Jakarta",
    "F4: Ngeri-Ngeri Sedap",
    "F5: Pengabdi Setan 2",
    "F6: Cek Toko Sebelah"
]

R = np.array([
    [5.0,    4.0,    np.nan, 2.0,    5.0,    np.nan],
    [4.0,    5.0,    3.0,    np.nan, 4.0,    2.0],
    [1.0,    2.0,    5.0,    4.0,    np.nan, 5.0],
    [np.nan, 1.0,    4.0,    5.0,    2.0,    5.0],
    [5.0,    np.nan, 2.0,    2.0,    5.0,    1.0]
], dtype=float)

# ==========================================================
# FUNGSI ALGORITMA INTI MANUAL (TANPA SOLVER INSTAN)
# ==========================================================
def matmul_manual(A, B):
    baris_A, kolom_A = len(A), len(A[0])
    baris_B, kolom_B = len(B), len(B[0])
    hasil = [[0.0 for _ in range(kolom_B)] for _ in range(baris_A)]
    for i in range(baris_A):
        for j in range(kolom_B):
            total = 0.0
            for k in range(kolom_A):
                total += A[i][k] * B[k][j]
            hasil[i][j] = total
    return np.array(hasil)

def cosine_similarity_manual(v1, v2):
    dot, norm1_sq, norm2_sq, irisan = 0.0, 0.0, 0.0, 0
    for a, b in zip(v1, v2):
        if not np.isnan(a) and not np.isnan(b):
            dot += a * b
            norm1_sq += a ** 2
            norm2_sq += b ** 2
            irisan += 1
    if irisan == 0 or norm1_sq == 0 or norm2_sq == 0:
        return 0.0
    return dot / ((norm1_sq ** 0.5) * (norm2_sq ** 0.5))

def eliminasi_gauss_manual(A, b):
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    langkah = []
    for i in range(n):
        max_row = max(range(i, n), key=lambda r: abs(M[r][i]))
        if max_row != i:
            M[i], M[max_row] = M[max_row], M[i]
            langkah.append(f"Tukar baris {i+1} dan baris {max_row+1}")
        pivot = M[i][i]
        for j in range(i + 1, n):
            faktor = M[j][i] / pivot
            for k in range(i, n + 1):
                M[j][k] -= faktor * M[i][k]
            langkah.append(f"B{j+1} = B{j+1} - ({faktor:.3f}) × B{i+1}")
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (M[i][n] - s) / M[i][i]
    return x, np.array(M), langkah

# Hitung matriks kemiripan antar pengguna
n_users = R.shape[0]
sim_matrix = np.zeros((n_users, n_users))
for i in range(n_users):
    for j in range(n_users):
        sim_matrix[i][j] = cosine_similarity_manual(R[i], R[j])

# ==========================================================
# SIDEBAR INTERAKTIF
# ==========================================================
with st.sidebar:
    st.markdown("## ⚙️ Kontrol Aplikasi")
    pilihan_user = st.selectbox("Pilih Pengguna Target:", users)
    st.divider()
    st.markdown("### 📌 Tentang Proyek")
    st.write(
        "Aplikasi **Sistem Rekomendasi Film Indonesia** ini menerapkan "
        "algoritma **Aljabar Matriks** secara manual (Cosine Similarity, "
        "Perkalian Matriks, dan Eliminasi Gauss)."
    )
    st.caption("Dataset: Simulasi Sintetis (5×6) • Skala 1–5")

target_idx = users.index(pilihan_user)

# Hitung prediksi untuk pengguna terpilih
prediksi = []
for m_idx, m_name in enumerate(movies):
    if np.isnan(R[target_idx, m_idx]):
        num, den = 0.0, 0.0
        for u_idx in range(n_users):
            if u_idx != target_idx and not np.isnan(R[u_idx, m_idx]):
                num += sim_matrix[target_idx, u_idx] * R[u_idx, m_idx]
                den += abs(sim_matrix[target_idx, u_idx])
        skor = num / den if den != 0 else 0.0
        prediksi.append((m_name, round(skor, 2), "Belum ditonton (Prediksi)"))
    else:
        prediksi.append((m_name, R[target_idx, m_idx], "Sudah dirating"))

prediksi_sorted = sorted(prediksi, key=lambda x: x[1], reverse=True)
df_pred = pd.DataFrame(prediksi_sorted, columns=["Film", "Skor", "Status"])
film_belum = df_pred[df_pred["Status"] == "Belum ditonton (Prediksi)"]

# ==========================================================
# HERO HEADER
# ==========================================================
st.markdown(f"""
<div class="hero-box">
    <div class="hero-title">🎬 SineMatriks — Rekomendasi Film Indonesia</div>
    <div class="hero-subtitle">
        Proyek Akhir Aljabar Matriks • Menampilkan prediksi cerdas untuk <b>{pilihan_user}</b>
    </div>
</div>
""", unsafe_allow_html=True)

# Ringkasan Metric Cards
m1, m2, m3, m4 = st.columns(4)
m1.metric("👥 Jumlah Pengguna", f"{R.shape[0]} Orang")
m2.metric("🎞️ Jumlah Film", f"{R.shape[1]} Judul")
m3.metric("⭐ Skala Rating", "1 – 5")
if not film_belum.empty:
    top_new = film_belum.iloc[0]
    m4.metric("🏆 Prediksi Baru Terbaik", f"{top_new['Skor']}", top_new['Film'].split(": ")[1])
else:
    m4.metric("🏆 Status", "Lengkap")

st.write("")

# ==========================================================
# TAMPILAN TAB WEB
# ==========================================================
tab1, tab2 = st.tabs(["🍿 Rekomendasi Film", "📐 Modul Eksplorasi 7 Materi"])

with tab1:
    col_left, col_right = st.columns([1.15, 1])

    with col_left:
        st.subheader(f"Top 3 Skor Tertinggi untuk {pilihan_user}")
        for i, row in df_pred.head(3).reset_index(drop=True).iterrows():
            card_class = "movie-card movie-card-top" if i == 0 else "movie-card"
            st.markdown(f"""
            <div class="{card_class}">
                <div class="movie-rank">Peringkat #{i+1}</div>
                <div class="movie-title">{row['Film']}</div>
                <div class="movie-meta">
                    Skor: <span class="score-badge">★ {row['Skor']}</span> &nbsp;•&nbsp; {row['Status']}
                </div>
            </div>
            """, unsafe_allow_html=True)

        if not film_belum.empty:
            st.success(
                f"💡 **Rekomendasi tontonan baru terbaik:** {film_belum.iloc[0]['Film']} "
                f"(prediksi skor **{film_belum.iloc[0]['Skor']}**)"
            )

    with col_right:
        st.subheader("Grafik Perbandingan Skor Film")
        st.bar_chart(df_pred.set_index("Film")["Skor"], color="#7C3AED")

    st.divider()

    st.subheader("📋 Daftar Lengkap & Matriks Rating Awal (R)")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.caption(f"Detail skor untuk **{pilihan_user}**:")
        st.dataframe(df_pred, use_container_width=True, hide_index=True)
    with c2:
        st.caption("Matriks Rating Awal (`None`/`NaN` = belum ditonton, bukan 0):")
        df_R = pd.DataFrame(R, index=users, columns=movies)
        st.dataframe(df_R, use_container_width=True)

with tab2:
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("1. Dasar Matriks: Transpose (Rᵀ)")
        st.dataframe(pd.DataFrame(R.T, index=movies, columns=users), use_container_width=True)

        st.subheader("3. Determinan Sub-Matriks 2×2")
        sub_mat = np.array([[5.0, 4.0], [4.0, 5.0]])
        det_val = sub_mat[0, 0] * sub_mat[1, 1] - sub_mat[0, 1] * sub_mat[1, 0]
        st.write("Sub-matriks 2×2 (U1 & U2 pada F1 & F2):", sub_mat.tolist())
        st.info(f"Determinan (manual) = **{det_val:.2f}** → Status: **Non-singular (det ≠ 0)**")

        st.subheader("5. Transformasi Linier (Skor Fitur × Bobot)")
        A_spl = [[2.0, 1.0, 1.0], [1.0, 3.0, 1.0], [1.0, 1.0, 2.0]]
        b_spl = [1.4, 1.6, 1.1]
        w, ref_mat, langkah_obe = eliminasi_gauss_manual(A_spl, b_spl)
        fitur_film = np.array([[0.9, 0.8, 0.9], [0.7, 0.9, 0.8]])
        skor_trans = matmul_manual(fitur_film, np.array([[val] for val in w]))
        st.write("Skor Transformasi (F3: 13 Bom di Jakarta & F6: Cek Toko Sebelah):", np.round(skor_trans.flatten(), 3).tolist())

    with col_b:
        st.subheader("2. Ruang Vektor: Matriks Kemiripan")
        df_sim = pd.DataFrame(np.round(sim_matrix, 3), index=users, columns=users)
        st.dataframe(
            df_sim.style.background_gradient(cmap="Purples", vmin=0.5, vmax=1.0).format("{:.3f}"),
            use_container_width=True
        )

        st.subheader("4. OBE & SPL: Bobot Kriteria (A·w = b)")
        for l in langkah_obe:
            st.text("• " + l)
        st.write("**Matriks Eselon Baris (REF):**", np.round(ref_mat, 3))
        st.success(f"Solusi bobot w = {[round(val, 3) for val in w]}")

        st.subheader("6. Nilai & Vektor Eigen")
        evals, evecs = np.linalg.eig(sim_matrix)
        lam1 = evals[0].real
        v1 = evecs[:, 0].real
        kiri = matmul_manual(sim_matrix, v1.reshape(-1, 1)).flatten()
        kanan = lam1 * v1
        st.write(f"**Eigenvalue dominan (λ₁):** `{lam1:.4f}`")
        st.write(f"**Verifikasi selisih maks |A·v − λ·v|:** `{np.max(np.abs(kiri - kanan)):.2e}`")