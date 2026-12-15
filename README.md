# E-Commerce Customer Churn Dashboard (Revisi)

Dashboard ini disesuaikan dengan notebook revisi penelitian:
**Analisis Komparatif Penanganan Imbalanced Data pada Prediksi Customer Churn E-Commerce Berbasis Machine Learning dan SHAP.**

## Isi repository yang dibutuhkan

Simpan file berikut di folder utama repository GitHub:

```text
repository/
├── app.py
├── requirements.txt
├── model_final_churn.joblib
├── revisi_ranking_16_eksperimen_5fold_cv.csv
├── revisi_delta_baseline_5fold_cv.csv
├── revisi_evaluasi_final_test.csv
├── revisi_shap_importance.csv
└── data_ecommerce_customer_churn.csv   # opsional untuk dashboard; tidak dibutuhkan untuk prediksi
```

**Penting:** `model_final_churn.joblib` wajib tersedia dan harus merupakan file yang dihasilkan oleh notebook revisi. File model tidak dibuat ulang oleh dashboard. Empat file CSV hasil eksperimen bersifat opsional karena app memiliki fallback hasil yang tercatat di output notebook, tetapi sebaiknya tetap diunggah agar dashboard membaca file hasil aktual.

## Cara menjalankan lokal

Gunakan Python 3.12 agar lingkungan lebih mudah disamakan dengan deployment.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Upload/replace `app.py` dan `requirements.txt` ke root repository GitHub.
2. Pastikan `model_final_churn.joblib` tetap berada di root repository.
3. Pastikan CSV hasil eksperimen yang tersedia ikut diunggah.
4. Buka https://share.streamlit.io/
5. Pilih repository, branch `main`, dan entrypoint `app.py`.
6. Deploy atau reboot aplikasi yang sudah ada.

Community Cloud menggunakan file dalam repository GitHub dan menginstal dependency dari `requirements.txt`.

## Perubahan utama dari app sebelumnya

- Menyesuaikan nama model dan skenario final dengan artefak dari notebook revisi.
- Memastikan preprocessing sama dengan notebook: kategori `Mobile` digabung menjadi `Mobile Phone`, median imputation numerik, most-frequent imputation kategorikal, dan One-Hot Encoding.
- Memperbaiki ketidaksesuaian lama: `WarehouseToHome > 100` tidak lagi otomatis diubah menjadi missing, karena notebook revisi mempertahankan nilai 127.
- Mempertahankan tampilan dashboard awal: sidebar gelap, kartu ringkasan, Single Input, Batch CSV, dan Model Overview.
- Menampilkan hasil 16 eksperimen, evaluasi test set, delta terhadap baseline, dan global SHAP.
- Rekomendasi retensi dibatasi pada kolom yang benar-benar tersedia dalam dataset/model. Referensi jurnal ditampilkan sebagai dukungan konteks, bukan klaim kausal.

## Hasil final dari notebook revisi

Model final: **Random Forest + SMOTENC**.

Test set:
- Accuracy: 0.9113
- Precision: 0.6960
- Recall: 0.8131
- F1-score: 0.7500
- ROC-AUC: 0.9605
- PR-AUC: 0.7859

Global SHAP tertinggi:
1. Tenure: 0.17795
2. Complain: 0.08958
3. MaritalStatus_Single: 0.04934
4. NumberOfAddress: 0.04558
5. DaySinceLastOrder: 0.04085

Perbandingan dengan Random Forest Baseline:
- Recall meningkat dari 0.6729 menjadi 0.8131.
- Precision turun dari 0.7826 menjadi 0.6960.
- F1 meningkat dari 0.7236 menjadi 0.7500.
- ROC-AUC hampir sama: 0.9604 menjadi 0.9605.

Dashboard menampilkan trade-off tersebut agar interpretasi hasil tidak hanya berfokus pada accuracy.
