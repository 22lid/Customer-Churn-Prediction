# Prediksi Customer Churn E-Commerce (Machine Learning & SHAP)

Aplikasi web berbasis Streamlit untuk memprediksi risiko pelanggan berhenti bertransaksi (*customer churn*) pada platform *e-commerce*, lengkap dengan interpretasi faktor penyebab prediksi menggunakan **SHAP (SHapley Additive exPlanations)**.

Proyek ini merupakan implementasi dari penelitian skripsi berjudul:  
**"Analisis Komparatif Penanganan Imbalanced Data pada Prediksi Customer Churn E-Commerce Berbasis Machine Learning dan SHAP"**.

🔗 **Live Demo Aplikasi:** [Buka Aplikasi di Streamlit Cloud](https://wsepjrudl7zwcgqjxbv22b.streamlit.app)

---

## Fitur Utama Aplikasi

1. **Single Input (Prediksi Individual)**
   * Memprediksi peluang *churn* untuk satu profil pelanggan berdasarkan 10 variabel input (`Tenure`, `PreferedOrderCat`, `MaritalStatus`, `NumberOfAddress`, `DaySinceLastOrder`, `CashbackAmount`, `NumberOfDeviceRegistered`, `SatisfactionScore`, `Complain`, dan `WarehouseToHome`).
   * Menampilkan status prediksi (**AMAN** atau **BERISIKO CHURN**), persentase probabilitas, kategori tingkat risiko (*Low Risk*, *Medium Risk*, *High Risk*), grafik **SHAP Waterfall** untuk melihat faktor pendorong maupun penahan risiko, serta rekomendasi tindakan retensi.
2. **Batch CSV (Prediksi Massal)**
   * Memproses banyak data pelanggan sekaligus melalui unggahan file `.csv` (dilengkapi *template* CSV siap pakai) dan menyediakan hasil prediksi yang dapat diunduh kembali.
3. **Model Overview**
   * Menampilkan ringkasan spesifikasi model terbaik, tabel perbandingan evaluasi pada *test set*, serta peringkat fitur paling berpengaruh secara global (*Mean |SHAP Value|*).

---

## Ringkasan Metodologi & Hasil Evaluasi

* **Dataset:** Data pelanggan *e-commerce* dengan 10 fitur prediktor (7 numerik dan 3 kategorikal) serta target biner `Churn` (`0` = Tidak Churn, `1` = Churn). Setelah penghapusan baris duplikat identik untuk mencegah *data leakage*, diperoleh **3.269 baris data unik** (rasio *churn* 16,3%) yang dibagi secara stratified menjadi **80% Development Set** dan **20% Test Set**.
* **Pemodelan & Validasi:** Membandingkan 4 algoritma (*Random Forest*, *XGBoost*, *Decision Tree*, dan *Logistic Regression*) dengan 4 skenario penanganan *imbalanced data* (*Baseline*, *Class Weighting*, *SMOTENC*, dan *Random Undersampling*) menggunakan **5-Fold Stratified Cross-Validation**.
* **Model Terbaik:** **Random Forest + SMOTENC** (*Decision Threshold* = `0.50`).

### Kinerja Model pada Test Set (20% Unseen Data)

| Model | Skenario | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **SMOTENC** | **0.9190** | **0.7143** | **0.8411** | **0.7725** | **0.9616** | **0.7981** |
| Random Forest | Baseline | 0.9174 | 0.7912 | 0.6729 | 0.7273 | 0.9605 | 0.7828 |

Berdasarkan analisis SHAP pada keseluruhan *test set*, variabel yang paling memengaruhi prediksi *churn* secara berurutan meliputi **`Tenure`**, **`Complain`**, **`MaritalStatus_Single`**, **`NumberOfAddress`**, dan **`DaySinceLastOrder`**.

---

## Struktur Repository

```text
Customer-Churn-Prediction/
├── app.py                              # Kode utama aplikasi web Streamlit
├── model_final_churn.joblib            # Paket model terbaik (Random Forest + SMOTENC) & artefak preprocessing
├── data_ecommerce_customer_churn.csv   # Dataset penelitian
├── revisi_evaluasi_final_test.csv      # Hasil evaluasi model pada test set
├── revisi_shap_importance.csv          # Skor global feature importance (Mean |SHAP|)
├── requirements.txt                    # Daftar dependensi pustaka Python
└── README.md                           # Dokumentasi proyek
