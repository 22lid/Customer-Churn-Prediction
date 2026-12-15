# Customer Churn Dashboard

## File yang dibutuhkan
Letakkan file berikut dalam folder yang sama dengan `app.py`:
- `model_final_churn.joblib` — wajib, model dan preprocessing hasil notebook revisi.
- `data_ecommerce_customer_churn.csv` — opsional untuk menampilkan distribusi target pada Summary Model.
- `revisi_ranking_16_eksperimen_5fold_cv.csv` — hasil ranking 16 eksperimen.
- `revisi_evaluasi_final_test.csv` — hasil evaluasi test set.
- `revisi_shap_importance.csv` — global feature importance SHAP.
- `revisi_delta_baseline_5fold_cv.csv` — perbandingan metrik terhadap Baseline.

CSV hasil eksperimen bersifat opsional karena aplikasi memiliki fallback untuk beberapa bagian Summary Model.

## Menjalankan aplikasi
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Menu dashboard
- **Single Input**: kamus variabel terpisah sebelum form, prediksi satu pelanggan, probabilitas churn, SHAP lokal, dan saran tindak lanjut.
- **Batch CSV**: prediksi banyak pelanggan, ringkasan risiko, hasil per pelanggan, prioritas tindak lanjut, dan evaluasi terhadap label aktual jika kolom `Churn` disertakan.
- **Summary Model**: detail model final, metrik test set, hasil 5-Fold CV, perbandingan 16 eksperimen, perbandingan SMOTENC dengan Baseline, distribusi target, dan global SHAP.

Nama variabel dan nilai kategori tetap menggunakan istilah asli berbahasa Inggris sesuai dataset. Arti variabel ditampilkan dalam tabel kamus yang terpisah dari kolom input.
