import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st

from train_model import (
    DATA_PATH,
    BUNDLE_PATH,
    NUMERIC_COLS,
    CATEGORICAL_COLS,
    train_and_save,
    transform_features,
    extract_class1_shap,
)

st.set_page_config(
    page_title="Dashboard Prediksi Customer Churn",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_bundle():
    if not os.path.exists(BUNDLE_PATH):
        with st.spinner("Melatih model Random Forest + SMOTENC untuk pertama kali..."):
            return train_and_save()
    return joblib.load(BUNDLE_PATH)


@st.cache_data
def load_dataset():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None


def get_risk_level(prob, threshold):
    if prob >= max(threshold, 0.70):
        return "Tinggi", "#dc2626"
    if prob >= threshold:
        return "Menengah (Waspada)", "#d97706"
    return "Rendah (Aman)", "#16a34a"


def generate_recommendations(row_dict, prob, threshold):
    recs = []
    if prob < threshold:
        return ["Pertahankan layanan saat ini dan kirimkan program loyalitas berkala."]
    if row_dict["Complain"] == 1:
        recs.append("Prioritaskan follow-up tim Customer Service untuk menyelesaikan keluhan pelanggan.")
    if row_dict["Tenure"] <= 3:
        recs.append("Berikan program onboarding/voucher khusus pelanggan baru (tenure rendah rentan churn).")
    if row_dict["SatisfactionScore"] <= 2:
        recs.append("Kirim survei singkat disertai kompensasi voucher untuk memperbaiki kepuasan.")
    if row_dict["DaySinceLastOrder"] >= 7:
        recs.append("Aktifkan kampanye re-engagement (email/push notification dengan promo personal).")
    if row_dict["CashbackAmount"] < 150:
        recs.append("Tawarkan tambahan cashback atau gratis ongkir pada transaksi berikutnya.")
    if not recs:
        recs.append("Berikan penawaran retensi personal berdasarkan kategori belanja favoritnya.")
    return recs


bundle = load_bundle()
df_raw = load_dataset()

# Sidebar Navigasi
st.sidebar.title("Customer Churn AI")
st.sidebar.caption(f"Model Aktif: **{bundle['model_name']}**")
menu = st.sidebar.radio(
    "Pilih Menu:",
    [
        "1. Ringkasan Data (EDA)",
        "2. Prediksi Individual + SHAP",
        "3. Prediksi Massal (CSV)",
        "4. Performa Model & SHAP Global",
    ],
)

threshold = st.sidebar.slider(
    "Ambang Batas (Threshold) Churn",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
    help="Turunkan threshold jika ingin menangkap lebih banyak pelanggan berisiko churn (Recall lebih tinggi).",
)

# ==========================================================
# MENU 1: RINGKASAN DATA (EDA)
# ==========================================================
if menu == "1. Ringkasan Data (EDA)":
    st.title("Ringkasan Data Customer Churn E-Commerce")
    if df_raw is None:
        st.warning(f"File `{DATA_PATH}` tidak ditemukan di folder proyek.")
    else:
        total_cust = len(df_raw)
        churn_rate = df_raw["Churn"].mean() * 100
        complain_rate = df_raw["Complain"].mean() * 100
        avg_cashback = df_raw["CashbackAmount"].mean()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Pelanggan", f"{total_cust:,}")
        c2.metric("Tingkat Churn", f"{churn_rate:.1f}%")
        c3.metric("Pelanggan Komplain", f"{complain_rate:.1f}%")
        c4.metric("Rata-rata Cashback", f"{avg_cashback:.2f}")

        st.divider()
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("Tingkat Churn Berdasarkan Komplain")
            comp_churn = df_raw.groupby("Complain")["Churn"].mean() * 100
            comp_churn.index = ["Tidak Komplain (0)", "Pernah Komplain (1)"]
            fig, ax = plt.subplots(figsize=(5, 3.5))
            bars = ax.bar(comp_churn.index, comp_churn.values, color=["#3b82f6", "#ef4444"])
            ax.set_ylabel("Persentase Churn (%)")
            ax.set_ylim(0, max(comp_churn.values) + 10)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1, f"{h:.1f}%", ha="center")
            st.pyplot(fig)
            plt.close(fig)

        with col_right:
            st.subheader("Tingkat Churn per Kategori Pesanan")
            cat_churn = (
                df_raw.groupby("PreferedOrderCat")["Churn"]
                .mean()
                .sort_values(ascending=True)
                * 100
            )
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.barh(cat_churn.index, cat_churn.values, color="#6366f1")
            ax.set_xlabel("Persentase Churn (%)")
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Contoh Data Pelanggan")
        st.dataframe(df_raw.head(20), use_container_width=True)

# ==========================================================
# MENU 2: PREDIKSI INDIVIDUAL + SHAP
# ==========================================================
elif menu == "2. Prediksi Individual + SHAP":
    st.title("Prediksi Churn Individual & Interpretasi SHAP")
    stats = bundle["ui_defaults"]["numeric_stats"]

    with st.form("form_prediksi"):
        col1, col2, col3 = st.columns(3)
        with col1:
            tenure = st.number_input("Tenure (Bulan Berlangganan)", 0.0, 100.0, float(stats["Tenure"]["median"]), step=1.0)
            warehouse = st.number_input("Jarak Gudang ke Rumah (WarehouseToHome)", 1.0, 150.0, float(stats["WarehouseToHome"]["median"]), step=1.0)
            devices = st.slider("Jumlah Perangkat Terdaftar", 1, 10, int(stats["NumberOfDeviceRegistered"]["median"]))
            address = st.number_input("Jumlah Alamat Tersimpan", 1, 30, int(stats["NumberOfAddress"]["median"]), step=1)

        with col2:
            order_cat = st.selectbox("Kategori Pesanan Favorit", bundle["ui_defaults"]["order_cat_options"])
            marital = st.selectbox("Status Pernikahan", bundle["ui_defaults"]["marital_options"])
            satisfaction = st.slider("Skor Kepuasan (1 = Sangat Rendah, 5 = Sangat Puas)", 1, 5, int(stats["SatisfactionScore"]["median"]))

        with col3:
            complain_label = st.selectbox("Pernah Mengajukan Komplain?", ["Tidak (0)", "Ya (1)"])
            complain = 1 if "Ya" in complain_label else 0
            days_last = st.number_input("Hari Sejak Order Terakhir", 0.0, 100.0, float(stats["DaySinceLastOrder"]["median"]), step=1.0)
            cashback = st.number_input("Cashback Amount", 0.0, 500.0, float(round(stats["CashbackAmount"]["median"], 2)), step=5.0)

        submitted = st.form_submit_button("Prediksi Sekarang", type="primary", use_container_width=True)

    if submitted:
        input_dict = {
            "Tenure": tenure,
            "WarehouseToHome": warehouse,
            "NumberOfDeviceRegistered": devices,
            "SatisfactionScore": satisfaction,
            "NumberOfAddress": address,
            "Complain": complain,
            "DaySinceLastOrder": days_last,
            "CashbackAmount": cashback,
            "MaritalStatus": marital,
            "PreferedOrderCat": order_cat,
        }
        input_df = pd.DataFrame([input_dict])

        X_proc = transform_features(
            input_df,
            bundle["num_imp"],
            bundle["cat_imp"],
            bundle["ord_enc"],
            bundle["col_transformer"],
        )
        prob = float(bundle["model"].predict_proba(X_proc)[0, 1])
        pred_label = "BERISIKO CHURN" if prob >= threshold else "TIDAK CHURN"
        risk_text, risk_color = get_risk_level(prob, threshold)

        st.divider()
        r1, r2, r3 = st.columns(3)
        r1.metric("Probabilitas Churn", f"{prob * 100:.1f}%")
        r2.metric("Keputusan Prediksi", pred_label)
        r3.markdown(
            f"**Tingkat Risiko:**<br><span style='color:{risk_color}; font-size:24px; font-weight:bold;'>{risk_text}</span>",
            unsafe_allow_html=True,
        )

        # Penjelasan SHAP Lokal
        explainer = shap.TreeExplainer(bundle["model"])
        sv = extract_class1_shap(explainer.shap_values(X_proc))[0]

        shap_df = pd.DataFrame(
            {"Fitur": bundle["feature_names"], "SHAP": sv}
        )
        shap_df["Abs"] = shap_df["SHAP"].abs()
        top_shap = shap_df.sort_values("Abs", ascending=False).head(8).sort_values("SHAP")

        col_chart, col_rec = st.columns([1.3, 1])
        with col_chart:
            st.subheader("Faktor Pendorong Prediksi (SHAP Lokal)")
            fig, ax = plt.subplots(figsize=(6.5, 4))
            colors = ["#ef4444" if v > 0 else "#2563eb" for v in top_shap["SHAP"]]
            ax.barh(top_shap["Fitur"], top_shap["SHAP"], color=colors)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Kontribusi SHAP (Merah = Naikkan Risiko, Biru = Turunkan Risiko)")
            st.pyplot(fig)
            plt.close(fig)

        with col_rec:
            st.subheader("Rekomendasi Tindakan")
            for rec in generate_recommendations(input_dict, prob, threshold):
                st.info(rec)

# ==========================================================
# MENU 3: PREDIKSI MASSAL (BATCH CSV)
# ==========================================================
elif menu == "3. Prediksi Massal (CSV)":
    st.title("Prediksi Massal (Batch Upload CSV)")
    required_cols = NUMERIC_COLS + CATEGORICAL_COLS
    st.write("Unggah file CSV yang berisi kolom:", ", ".join(f"`{c}`" for c in required_cols))

    # Template CSV agar mudah diuji
    template_df = pd.DataFrame(
        [
            {
                "Tenure": 1.0,
                "WarehouseToHome": 20.0,
                "NumberOfDeviceRegistered": 4,
                "SatisfactionScore": 2,
                "NumberOfAddress": 3,
                "Complain": 1,
                "DaySinceLastOrder": 5.0,
                "CashbackAmount": 140.5,
                "MaritalStatus": "Single",
                "PreferedOrderCat": "Mobile Phone",
            }
        ]
    )
    st.download_button(
        "Unduh Template CSV",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="template_prediksi_churn.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload file CSV pelanggan", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in required_cols if c not in batch_df.columns]
        if missing:
            st.error(f"Kolom wajib tidak ditemukan di CSV: {missing}")
        else:
            X_batch = transform_features(
                batch_df[required_cols],
                bundle["num_imp"],
                bundle["cat_imp"],
                bundle["ord_enc"],
                bundle["col_transformer"],
            )
            probs = bundle["model"].predict_proba(X_batch)[:, 1]
            result_df = batch_df.copy()
            result_df["Probabilitas_Churn"] = np.round(probs, 4)
            result_df["Prediksi_Churn"] = (probs >= threshold).astype(int)
            result_df["Status_Risiko"] = [get_risk_level(p, threshold)[0] for p in probs]

            n_high = int((result_df["Prediksi_Churn"] == 1).sum())
            st.success(
                f"Selesai memprediksi {len(result_df):,} pelanggan. "
                f"Terdeteksi **{n_high:,} pelanggan ({n_high / len(result_df) * 100:.1f}%)** berisiko churn."
            )

            only_churn = st.checkbox("Tampilkan hanya pelanggan berisiko churn")
            view_df = result_df[result_df["Prediksi_Churn"] == 1] if only_churn else result_df
            st.dataframe(view_df.sort_values("Probabilitas_Churn", ascending=False), use_container_width=True)

            st.download_button(
                "Unduh Hasil Prediksi (CSV)",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_churn.csv",
                mime="text/csv",
                type="primary",
            )

# ==========================================================
# MENU 4: PERFORMA MODEL & SHAP GLOBAL
# ==========================================================
elif menu == "4. Performa Model & SHAP Global":
    st.title("Evaluasi Model & Interpretasi SHAP Global")
    m = bundle["metrics"]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Accuracy", f"{m['Accuracy']:.4f}")
    c2.metric("Precision", f"{m['Precision']:.4f}")
    c3.metric("Recall", f"{m['Recall']:.4f}")
    c4.metric("F1-Score", f"{m['F1']:.4f}")
    c5.metric("ROC-AUC", f"{m['ROC_AUC']:.4f}")
    c6.metric("PR-AUC", f"{m['PR_AUC']:.4f}")

    st.divider()
    col_cm, col_shap = st.columns([1, 1.3])

    with col_cm:
        st.subheader("Confusion Matrix (Test Set)")
        cm_df = pd.DataFrame(
            bundle["confusion_matrix"],
            index=["Aktual Tidak Churn", "Aktual Churn"],
            columns=["Prediksi Tidak Churn", "Prediksi Churn"],
        )
        st.table(cm_df)

    with col_shap:
        st.subheader("Top 10 Fitur Paling Berpengaruh (Mean |SHAP|)")
        top10 = bundle["global_shap"].head(10).sort_values("Mean_abs_SHAP", ascending=True)
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.barh(top10["Fitur"], top10["Mean_abs_SHAP"], color="#0ea5e9")
        ax.set_xlabel("Rata-rata |SHAP value|")
        st.pyplot(fig)
        plt.close(fig)