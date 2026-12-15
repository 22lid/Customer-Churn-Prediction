# Customer Churn Dashboard

## File yang dibutuhkan
Letakkan file berikut di folder yang sama dengan `app.py`:
- `model_final_churn.joblib`
- `data_ecommerce_customer_churn.csv` (opsional untuk dashboard saat ini)
- `revisi_ranking_16_eksperimen_5fold_cv.csv` (opsional; tersedia fallback)
- `revisi_evaluasi_final_test.csv` (opsional; tersedia fallback)
- `revisi_shap_importance.csv` (opsional; tersedia fallback)
- `revisi_delta_baseline_5fold_cv.csv` (opsional)

## Menjalankan aplikasi
```bash
pip install -r requirements.txt
streamlit run app.py
```

Menu dashboard:
- **Single Input**: prediksi satu pelanggan, SHAP lokal, dan rekomendasi retensi.
- **Batch CSV**: prediksi banyak pelanggan sekaligus.
- **Summary Model**: ringkasan model final, evaluasi test set, 16 eksperimen 5-Fold CV, perbandingan baseline, dan global SHAP.

Nama variabel dataset tetap menggunakan istilah aslinya dalam Bahasa Inggris. Keterangan singkat dalam Bahasa Indonesia ditampilkan di dekat kolom input dan pada bagian Keterangan Variabel.
