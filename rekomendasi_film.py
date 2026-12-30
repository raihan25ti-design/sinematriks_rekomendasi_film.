import numpy as np

# ==========================================================
# DATA AWAL: MATRIKS RATING R (5 Pengguna x 6 Film)
# NaN = Belum dirating (BUKAN 0)
# ==========================================================
users = ["U1 (Andi)", "U2 (Budi)", "U3 (Citra)", "U4 (Deni)", "U5 (Eka)"]
movies = ["F1: Interstellar", "F2: Inception", "F3: Avengers",
          "F4: Coco", "F5: Parasite", "F6: Toy Story"]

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

# 1. Manual: Perkalian Matriks
def matmul_manual(A, B):
    baris_A, kolom_A = len(A), len(A[0])
    baris_B, kolom_B = len(B), len(B[0])
    if kolom_A != baris_B:
        raise ValueError("Dimensi matriks tidak sesuai untuk perkalian!")
    hasil = [[0.0 for _ in range(kolom_B)] for _ in range(baris_A)]
    for i in range(baris_A):
        for j in range(kolom_B):
            total = 0.0
            for k in range(kolom_A):
                total += A[i][k] * B[k][j]
            hasil[i][j] = total
    return np.array(hasil)

# 2. Manual: Cosine Similarity (hanya irisan item yang sama-sama dirating)
def cosine_similarity_manual(v1, v2):
    dot = 0.0
    norm1_sq = 0.0
    norm2_sq = 0.0
    irisan = 0
    for a, b in zip(v1, v2):
        if not np.isnan(a) and not np.isnan(b):
            dot += a * b
            norm1_sq += a ** 2
            norm2_sq += b ** 2
            irisan += 1
    if irisan == 0 or norm1_sq == 0 or norm2_sq == 0:
        return 0.0, irisan
    return dot / ((norm1_sq ** 0.5) * (norm2_sq ** 0.5)), irisan

# 3. Manual: Eliminasi Gauss (OBE) untuk SPL A*w = b
def eliminasi_gauss_manual(A, b):
    n = len(b)
    # Bentuk matriks augmented [A | b]
    M = [list(A[i]) + [b[i]] for i in range(n)]
    print("Matriks Augmented Awal [A | b]:")
    for row in M:
        print([round(x, 3) for x in row])

    # Eliminasi maju
    for i in range(n):
        # Partial pivoting agar tidak membagi dengan 0
        max_row = max(range(i, n), key=lambda r: abs(M[r][i]))
        if abs(M[max_row][i]) < 1e-12:
            raise ValueError("Matriks singular, tidak memiliki solusi tunggal!")
        if max_row != i:
            M[i], M[max_row] = M[max_row], M[i]
            print(f"-> OBE: Tukar baris {i+1} dan baris {max_row+1}")

        pivot = M[i][i]
        for j in range(i + 1, n):
            faktor = M[j][i] / pivot
            for k in range(i, n + 1):
                M[j][k] -= faktor * M[i][k]
            print(f"-> OBE: B{j+1} = B{j+1} - ({faktor:.3f})*B{i+1}")

    print("\nMatriks Eselon Baris (REF):")
    for row in M:
        print([round(x, 3) for x in row])

    # Substitusi balik
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (M[i][n] - s) / M[i][i]
    return x

# ==========================================================
# 1. DASAR MATRIKS
# ==========================================================
print("=== 1. DASAR MATRIKS ===")
print(f"Ukuran Matriks Rating R: {R.shape[0]} pengguna x {R.shape[1]} film")
print("Transpose R^T (6 film x 5 pengguna):")
print(R.T)

# ==========================================================
# 2. RUANG VEKTOR & REKOMENDASI (COSINE SIMILARITY)
# ==========================================================
print("\n=== 2. RUANG VEKTOR (COSINE SIMILARITY) ===")
n_users = R.shape[0]
sim_matrix = np.zeros((n_users, n_users))

for i in range(n_users):
    for j in range(n_users):
        sim, irisan = cosine_similarity_manual(R[i], R[j])
        sim_matrix[i][j] = sim

print("Matriks Kemiripan Antar Pengguna (Cosine Similarity):")
print(np.round(sim_matrix, 3))

# Prediksi rating untuk U1 (Andi) pada film yang belum ditonton
target_idx = 0
print(f"\nPrediksi Skor Rekomendasi untuk {users[target_idx]}:")
prediksi = []
for m_idx, m_name in enumerate(movies):
    if np.isnan(R[target_idx, m_idx]):
        num, den = 0.0, 0.0
        for u_idx in range(n_users):
            if u_idx != target_idx and not np.isnan(R[u_idx, m_idx]):
                num += sim_matrix[target_idx, u_idx] * R[u_idx, m_idx]
                den += abs(sim_matrix[target_idx, u_idx])
        skor = num / den if den != 0 else 0.0
        prediksi.append((m_name, skor, "Belum ditonton"))
    else:
        prediksi.append((m_name, R[target_idx, m_idx], "Sudah dirating"))

# Urutkan skor tertinggi untuk menghasilkan rekomendasi teratas
prediksi_sorted = sorted(prediksi, key=lambda x: x[1], reverse=True)
print("Top 3 Rekomendasi / Skor Tertinggi:")
for rank, (nama, skor, status) in enumerate(prediksi_sorted[:3], 1):
    print(f"  {rank}. {nama} | Skor: {skor:.2f} ({status})")
print("Prediksi khusus film yang BELUM ditonton:")
for nama, skor, status in prediksi:
    if status == "Belum ditonton":
        print(f"  - {nama}: prediksi skor {skor:.2f}")

# ==========================================================
# 3. MODUL EKSPLORASI: OBE & SPL (PENCARIAN BOBOT KRITERIA)
# ==========================================================
print("\n=== 3. OBE & SPL (BOBOT KRITERIA A*w = b) ===")
# Contoh: mencari bobot w1 (genre), w2 (rating rata-rata), w3 (popularitas)
A_spl = [
    [2.0, 1.0, 1.0],
    [1.0, 3.0, 1.0],
    [1.0, 1.0, 2.0]
]
b_spl = [1.4, 1.6, 1.1]
w = eliminasi_gauss_manual(A_spl, b_spl)
print(f"\nSolusi Bobot w = {[round(val, 3) for val in w]}")
print("Interpretasi: Karena sistem punya solusi tunggal, bobot tiap kriteria terdefinisi jelas.")

# ==========================================================
# 4. MODUL EKSPLORASI: DETERMINAN SUB-MATRIKS
# ==========================================================
print("\n=== 4. DETERMINAN SUB-MATRIKS 2x2 ===")
sub_mat = np.array([[5.0, 4.0],
                    [4.0, 5.0]])
det_manual = sub_mat[0,0]*sub_mat[1,1] - sub_mat[0,1]*sub_mat[1,0]
print(f"Sub-matriks 2x2 (U1 & U2 pada F1 & F2):\n{sub_mat}")
print(f"Determinan (manual) = {det_manual:.2f}")
print("Status:", "Non-singular (det != 0)" if det_manual != 0 else "Singular (det == 0)")

# ==========================================================
# 5. MODUL EKSPLORASI: TRANSFORMASI LINIER
# ==========================================================
print("\n=== 5. TRANSFORMASI LINIER (SKOR PREDIKSI FITUR) ===")
# Matriks fitur 2 film x 3 kriteria (genre, rating rata-rata, popularitas)
fitur_film = np.array([
    [0.9, 0.8, 0.9], # F3: Avengers
    [0.7, 0.9, 0.8]  # F6: Toy Story
])
vektor_bobot = np.array([[val] for val in w])
skor_transformasi = matmul_manual(fitur_film, vektor_bobot)
print("Skor Transformasi Linier (fitur_film x bobot):")
print(np.round(skor_transformasi, 3))

# ==========================================================
# 6. MODUL EKSPLORASI: NILAI & VEKTOR EIGEN
# ==========================================================
print("\n=== 6. NILAI & VEKTOR EIGEN (MATRIKS KEMIRIPAN) ===")
eigenvalues, eigenvectors = np.linalg.eig(sim_matrix)
lam1 = eigenvalues[0].real
v1 = eigenvectors[:, 0].real
print(f"Eigenvalue dominan (lambda_1): {lam1:.4f}")
print(f"Eigenvector dominan (v1): {np.round(v1, 4)}")
kiri = matmul_manual(sim_matrix, v1.reshape(-1, 1)).flatten()
kanan = lam1 * v1
print(f"Verifikasi A*v  : {np.round(kiri, 4)}")
print(f"Verifikasi lam*v: {np.round(kanan, 4)}")
print(f"Selisih maksimum: {np.max(np.abs(kiri - kanan)):.2e}")