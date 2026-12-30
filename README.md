# Sistem Rekomendasi Film (Proyek 1 - Aljabar Matriks)

Aplikasi web interaktif berbasis Aljabar Matriks untuk memberikan rekomendasi film berdasarkan matriks rating pengguna (5 pengguna × 6 film, skala 1–5, `NaN` untuk film yang belum dirating). Dataset yang digunakan adalah **data simulasi/sintetis**.

## Fitur Utama & Modul Eksplorasi
- **Fitur Utama:** Matriks rating, *Cosine Similarity* manual, dan prediksi Top 3 rekomendasi film.
- **Modul Eksplorasi:** Transpose ($R^T$), Determinan sub-matriks $2 \times 2$, OBE/Eliminasi Gauss manual (SPL), Transformasi Linier, dan Nilai/Vektor Eigen.

## Cara Menjalankan Aplikasi Web
1. Instal library yang dibutuhkan:
   ```bash
   pip install numpy pandas streamlit