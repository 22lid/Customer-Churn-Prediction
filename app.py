import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN & GAYA TAMPILAN (CSS)
# ==============================================================================
st.set_page_config(
    page_title="Churn Predictor — E-Commerce Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Latar utama yang bersih */
    .stApp {
        background-color: #F4F6F9;
    }

    /* Styling Sidebar gelap seperti dashboard analitik */
    [data-testid="stSidebar"] {
        background-color: #1E293B;
        color: #F8FAFC;
    }
    [data-testid="stSidebar"] * {
        color: #F8FAFC;
    }
    [data-testid="stSidebar"] .stRadio label {
        font-size: 0.95rem;
        padding: 4px 0;
    }

    /* Kartu ringkasan model di sidebar */
    .sidebar-card {
        background-color: #283548;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .sidebar-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8 !important;
        margin-bottom: 3px;
    }
    .sidebar-value {
        font-size: 0.95rem;
        font-weight: 600;
        color: #F8FAFC !important;
    }
    .sidebar-sub {
        font-size: 0.80rem;
        color: #CBD5E1 !important;
        margin-top: 2px;
    }

    /* Kartu putih di area utama */
    .dashboard-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 20px 22px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 16px;
    }

    /* Header kelompok input */
    .group-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #1E293B;
        padding-bottom: 8px;
        margin-bottom: 12px;
        border-bottom: 2px solid #E2E8F0;
    }

    /* Kartu Status Prediksi (Aman vs Berisiko) */
    .status-box-safe {
        background-color: #ECFDF5;
        border: 1.5px solid #10B981;
        border-radius: 12px;
        padding: 24px 18px;
        text-align: center;
        height: 100%;
    }
    .status-box-risk {
        background-color: #FEF2F2;
        border: 1.5px solid #EF4444;
        border-radius: 12px;
        padding: 24px 18px;
        text-align: center;
        height: 100%;
    }
    .status-caption {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #64748B;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .status-title-safe {
        font-size: 2.0rem;
        font-weight: 800;
        color: #059669;
        margin: 6px 0;
    }
    .status-title-risk {
        font-size: 1.85rem;
        font-weight: 800;
        color: #DC2626;
        margin: 6px 0;
    }
    .status-desc {
        font-size: 0.88rem;
        color: #475569;
        margin-top: 6px;
    }

    /* Pill tingkat risiko */
    .risk-pill-low {
        display: inline-block;
        background-color: #D1FAE5;
        color: #065F46;
        font-weight: 600;
        font-size: 0.82rem;
        padding: 4px 12px;
        border-radius: 999px;
    }
    .risk-pill-med {
        display: inline-block;
        background-color: #FEF3C7;
        color: #92400E;
        font-weight: 600;
        font-size: 0.82rem;
        padding: 4px 12px;
        border-radius: 999px;
    }
    .risk-pill-high {
        display: inline-block;
        background-color: #FEE2E2;
        color: #991B1B;
        font-weight: 600;
        font-size: 0.82rem;
        padding: 4px 12px;
        border-radius: 999px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# KONSTANTA & FUNGSI BANTU
# ==============================================================================
NUM_COLS = [
    "Tenure",
    "WarehouseToHome",
    "NumberOfDeviceRegistered",
    "SatisfactionScore",
    "NumberOfAddress",
    "DaySinceLastOrder",
    "CashbackAmount",
]
CAT_SMOTE_COLS = ["PreferedOrderCat", "MaritalStatus", "Complain"]
OHE_COLS = ["PreferedOrderCat", "MaritalStatus"]


@st.cache_resource
def muat_model(path_file: str = "model_final_churn.joblib"):
    if not os.path.exists(path_file):
        return None
    return joblib.load(path_file)


@st.cache_data
def muat_csv_opsional(path_file: str):
    if os.path.exists(path_file):
        return pd.read_csv(path_file)
    return None


def siapkan_fitur(df_raw: pd.DataFrame, artefak: dict) -> pd.DataFrame:
    """Menjalankan preprocessing yang identik dengan pipeline pelatihan."""
    data = df_raw.copy()

    if "PreferedOrderCat" in data.columns:
        data["PreferedOrderCat"] = data["PreferedOrderCat"].replace({"Mobile": "Mobile Phone"})
    if "WarehouseToHome" in data.columns:
        data["WarehouseToHome"] = pd.to_numeric(data["WarehouseToHome"], errors="coerce")
        data.loc[data["WarehouseToHome"] > 100, "WarehouseToHome"] = np.nan

    num_df = pd.DataFrame(
        artefak["imp_num"].transform(data[NUM_COLS]),
        columns=NUM_COLS,
        index=data.index,
    )
    if artefak.get("scaler") is not None:
        num_df = pd.DataFrame(
            artefak["scaler"].transform(num_df),
            columns=NUM_COLS,
            index=data.index,
        )

    cat_df = pd.DataFrame(
        artefak["imp_cat"].transform(data[CAT_SMOTE_COLS]),
        columns=CAT_SMOTE_COLS,
        index=data.index,
    )
    cat_df["Complain"] = pd.to_numeric(cat_df["Complain"], errors="coerce").fillna(0).astype(int)

    ohe_df = pd.DataFrame(
        artefak["ohe"].transform(cat_df[OHE_COLS]),
        columns=artefak["ohe"].get_feature_names_out(OHE_COLS),
    )

    hasil = pd.concat(
        [
            num_df[NUM_COLS].astype(float).reset_index(drop=True),
            cat_df["Complain"].astype(int).rename("Complain").reset_index(drop=True),
            ohe_df.reset_index(drop=True),
        ],
        axis=1,
    )

    urutan_kolom = artefak.get("feature_names")
    if urutan_kolom:
        hasil = hasil.reindex(columns=urutan_kolom, fill_value=0)
    return hasil


def hitung_shap_individu(model, nama_model: str, X_satu_baris: pd.DataFrame):
    """Menghitung nilai SHAP dan base value untuk 1 baris pelanggan."""
    if nama_model in ["Random Forest", "Decision Tree", "XGBoost"]:
        explainer = shap.TreeExplainer(model)
        shap_raw = explainer.shap_values(X_satu_baris)
        if isinstance(shap_raw, list):
            nilai = np.asarray(shap_raw[1])[0]
            base_val = float(np.ravel(explainer.expected_value)[1])
        elif np.ndim(shap_raw) == 3:
            nilai = shap_raw[0, :, 1]
            base_val = float(np.ravel(explainer.expected_value)[1])
        else:
            nilai = np.asarray(shap_raw)[0]
            base_val = float(np.ravel(explainer.expected_value)[0])
    else:
        koef = np.ravel(model.coef_)
        nilai = koef * X_satu_baris.iloc[0].to_numpy(dtype=float)
        base_val = float(np.ravel(model.intercept_)[0])

    # Rapikan tampilan angka fitur pada grafik waterfall (bilangan bulat tampil tanpa .0)
    nilai_tampil = []
    for col, val in zip(X_satu_baris.columns, X_satu_baris.iloc[0].values):
        if col == "CashbackAmount":
            nilai_tampil.append(round(float(val), 1))
        else:
            nilai_tampil.append(int(round(float(val))))

    exp = shap.Explanation(
        values=nilai,
        base_values=base_val,
        data=np.array(nilai_tampil, dtype=object),
        feature_names=list(X_satu_baris.columns),
    )
    return exp, nilai


def kategori_risiko(peluang: float, ambang: float):
    if peluang >= max(0.75, ambang):
        return "High Risk", "risk-pill-high"
    if peluang >= ambang:
        return "Medium Risk", "risk-pill-med"
    return "Low Risk", "risk-pill-low"


def rekomendasi_bisnis(data_input: dict, peluang_churn: float, ambang: float) -> list[str]:
    saran = []
    if data_input["Complain"] == 1:
        saran.append(
            "Pelanggan memiliki riwayat **Complain = 1**. Segera lakukan follow-up oleh tim Customer Service untuk memastikan kendala terselesaikan."
        )
    if data_input["Tenure"] <= 3:
        saran.append(
            "Nilai **Tenure** masih rendah (pelanggan baru). Berikan promo transaksi awal atau program onboarding agar retensi meningkat."
        )
    if data_input["DaySinceLastOrder"] >= 10:
        saran.append(
            "Jarak **DaySinceLastOrder** sudah cukup lama. Kirim pengingat melalui push notification atau voucher gratis ongkir."
        )
    if data_input["SatisfactionScore"] <= 2:
        saran.append(
            "**SatisfactionScore** berada di level rendah. Tawarkan kompensasi ringan atau survei umpan balik singkat."
        )
    if not saran:
        if peluang_churn >= ambang:
            saran.append(
                "Kombinasi perilaku transaksi menunjukkan kecenderungan berhenti. Pertimbangkan pemberian penawaran **CashbackAmount** khusus."
            )
        else:
            saran.append(
                "Profil pelanggan tergolong stabil. Pertahankan kualitas layanan dan masukkan ke program loyalitas reguler."
            )
    return saran


# ==============================================================================
# MUAT MODEL
# ==============================================================================
paket = muat_model("model_final_churn.joblib")

if paket is None:
    st.error(
        "File `model_final_churn.joblib` tidak ditemukan. Pastikan file tersebut berada di folder utama repository GitHub."
    )
    st.stop()

model_aktif = paket["model"]
nama_model = paket["model_name"]
skenario_model = paket["skenario"]
ambang_keputusan = float(paket.get("threshold", 0.50))
artefak_prep = paket["preprocessing"]

opsi_order_cat = list(artefak_prep["ohe"].categories_[0])
opsi_marital = list(artefak_prep["ohe"].categories_[1])
jumlah_fitur_encoded = len(artefak_prep.get("feature_names", []))

# ==============================================================================
# SIDEBAR NAVIGASI & RINGKASAN MODEL
# ==============================================================================
with st.sidebar:
    st.markdown("## 🛒 Churn Predictor")
    st.caption("E-Commerce Customer Retention System")
    st.markdown("---")

    menu = st.radio(
        "Menu Navigasi",
        options=["Single Input", "Batch CSV", "Model Overview"],
        label_visibility="collapsed",
    )

    st.markdown("---")

    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-label">Model Terbaik</div>
            <div class="sidebar-value">{nama_model}</div>
            <div class="sidebar-sub">Resampling: {skenario_model}</div>
        </div>
        <div class="sidebar-card">
            <div class="sidebar-label">Fitur Input</div>
            <div class="sidebar-value">10 fitur asli → {jumlah_fitur_encoded} fitur encoded</div>
            <div class="sidebar-sub">7 numerik + 3 kategorikal (OHE)</div>
        </div>
        <div class="sidebar-card">
            <div class="sidebar-label">Target & Threshold</div>
            <div class="sidebar-value">Churn (1) / Tidak Churn (0)</div>
            <div class="sidebar-sub">Decision Threshold = {ambang_keputusan:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==============================================================================
# HALAMAN 1: SINGLE INPUT
# ==============================================================================
if menu == "Single Input":
    st.markdown("### Prediksi Risiko Customer Churn")
    st.caption(
        "Masukkan data profil dan aktivitas transaksi pelanggan pada form di bawah ini untuk memprediksi peluang berhenti (Churn) beserta faktor pendorongnya."
    )

    # Inisialisasi nilai default pada session_state agar tombol preset bisa mengisi otomatis
    default_values = {
        "in_tenure": 12,
        "in_order_cat": "Laptop & Accessory" if "Laptop & Accessory" in opsi_order_cat else opsi_order_cat[0],
        "in_marital": "Married" if "Married" in opsi_marital else opsi_marital[0],
        "in_address": 3,
        "in_day_last": 3,
        "in_cashback": 165.0,
        "in_devices": 3,
        "in_satisfaction": 4,
        "in_complain": 0,
        "in_warehouse": 12,
    }
    for k, v in default_values.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Tombol isi cepat untuk memudahkan demonstrasi
    col_preset1, col_preset2, _ = st.columns([1.3, 1.4, 3.3])
    with col_preset1:
        if st.button("Isi Contoh Profil Aman", use_container_width=True):
            st.session_state.update(default_values)
            st.rerun()
    with col_preset2:
        if st.button("Isi Contoh Profil Berisiko", use_container_width=True):
            st.session_state.update(
                {
                    "in_tenure": 1,
                    "in_order_cat": "Mobile Phone" if "Mobile Phone" in opsi_order_cat else opsi_order_cat[0],
                    "in_marital": "Single" if "Single" in opsi_marital else opsi_marital[0],
                    "in_address": 6,
                    "in_day_last": 14,
                    "in_cashback": 120.0,
                    "in_devices": 4,
                    "in_satisfaction": 2,
                    "in_complain": 1,
                    "in_warehouse": 22,
                }
            )
            st.rerun()

    # Form Input 3 Kolom
    with st.form("form_single_input"):
        st.markdown("#### 📋 Data Pelanggan")
        c1, c2, c3 = st.columns(3, gap="large")

        with c1:
            st.markdown('<div class="group-title">Profil Berlangganan</div>', unsafe_allow_html=True)
            tenure = st.slider(
                "Tenure (bulan)",
                min_value=0,
                max_value=72,
                key="in_tenure",
                help="Lama pelanggan berlangganan pada platform e-commerce (dalam bulan).",
            )
            order_cat = st.selectbox(
                "PreferedOrderCat",
                options=opsi_order_cat,
                key="in_order_cat",
                help="Kategori produk yang paling sering dibeli pelanggan.",
            )
            marital_status = st.selectbox(
                "MaritalStatus",
                options=opsi_marital,
                key="in_marital",
                help="Status pernikahan pelanggan.",
            )
            num_address = st.number_input(
                "NumberOfAddress",
                min_value=1,
                max_value=25,
                key="in_address",
                help="Jumlah alamat pengiriman yang tersimpan pada akun.",
            )

        with c2:
            st.markdown('<div class="group-title">Aktivitas & Transaksi</div>', unsafe_allow_html=True)
            day_since_last = st.number_input(
                "DaySinceLastOrder (hari)",
                min_value=0,
                max_value=60,
                key="in_day_last",
                help="Jumlah hari sejak transaksi terakhir dilakukan.",
            )
            cashback = st.number_input(
                "CashbackAmount (USD)",
                min_value=0.0,
                max_value=500.0,
                step=5.0,
                key="in_cashback",
                help="Rata-rata nilai cashback yang diterima pelanggan.",
            )
            num_devices = st.number_input(
                "NumberOfDeviceRegistered",
                min_value=1,
                max_value=10,
                key="in_devices",
                help="Jumlah perangkat yang terdaftar pada akun pelanggan.",
            )

        with c3:
            st.markdown('<div class="group-title">Kepuasan & Kendala</div>', unsafe_allow_html=True)
            satisfaction = st.slider(
                "SatisfactionScore (1–5)",
                min_value=1,
                max_value=5,
                key="in_satisfaction",
                help="Skor kepuasan pelanggan dari 1 (sangat tidak puas) hingga 5 (sangat puas).",
            )
            complain_pilihan = st.radio(
                "Complain (Riwayat Komplain)",
                options=[0, 1],
                format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)",
                horizontal=True,
                key="in_complain",
                help="Apakah pelanggan mengajukan keluhan dalam 1 bulan terakhir.",
            )
            warehouse_dist = st.number_input(
                "WarehouseToHome (km)",
                min_value=1,
                max_value=100,
                key="in_warehouse",
                help="Jarak pengiriman dari gudang ke alamat rumah pelanggan.",
            )

        st.markdown("")
        submit_btn = st.form_submit_button("🔍 Prediksi Risiko Churn", type="primary", use_container_width=True)

    # Hasil Prediksi (Langsung tampil saat pertama buka maupun setelah tombol diklik)
    input_dict = {
        "Tenure": float(tenure),
        "WarehouseToHome": float(warehouse_dist),
        "NumberOfDeviceRegistered": float(num_devices),
        "SatisfactionScore": float(satisfaction),
        "NumberOfAddress": float(num_address),
        "DaySinceLastOrder": float(day_since_last),
        "CashbackAmount": float(cashback),
        "PreferedOrderCat": order_cat,
        "MaritalStatus": marital_status,
        "Complain": int(complain_pilihan),
    }

    df_input = pd.DataFrame([input_dict])
    X_siap = siapkan_fitur(df_input, artefak_prep)

    peluang_churn = float(model_aktif.predict_proba(X_siap)[0, 1])
    peluang_aman = 1.0 - peluang_churn
    prediksi = 1 if peluang_churn >= ambang_keputusan else 0
    label_risiko, kelas_pill = kategori_risiko(peluang_churn, ambang_keputusan)

    st.markdown("---")
    st.markdown("#### 📊 Hasil Prediksi")

    col_res1, col_res2, col_res3 = st.columns([1.15, 1.25, 1.8], gap="medium")

    # Kolom 1: Status Prediksi
    with col_res1:
        if prediksi == 0:
            st.markdown(
                """
                <div class="status-box-safe">
                    <div class="status-caption">Status Prediksi</div>
                    <div class="status-title-safe">AMAN</div>
                    <div class="status-desc">Pelanggan diprediksi tetap bertahan (Tidak Churn)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="status-box-risk">
                    <div class="status-caption">Status Prediksi</div>
                    <div class="status-title-risk">BERISIKO CHURN</div>
                    <div class="status-desc">Pelanggan berpotensi tinggi berhenti bertransaksi</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Kolom 2: Probabilitas & Risk Level
    with col_res2:
        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.markdown("**Probabilitas Prediksi**")
        st.write(f"🔴 **Churn (1):** `{peluang_churn * 100:.1f}%`")
        st.progress(min(max(peluang_churn, 0.0), 1.0))

        st.write(f"🟢 **Tidak Churn (0):** `{peluang_aman * 100:.1f}%`")
        st.progress(min(max(peluang_aman, 0.0), 1.0))

        st.markdown(
            f'<div style="margin-top: 12px;">Risk Level: <span class="{kelas_pill}">{label_risiko}</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # Kolom 3: SHAP Waterfall Plot
    with col_res3:
        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.markdown("**SHAP — Faktor Pendorong Prediksi**")
        exp_individu, _ = hitung_shap_individu(model_aktif, nama_model, X_siap)

        plt.close("all")
        shap.plots.waterfall(exp_individu, max_display=8, show=False)
        fig = plt.gcf()
        fig.set_size_inches(6.8, 3.8)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    # Saran Tindak Lanjut
    with st.container():
        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.markdown("**💡 Rekomendasi Tindakan Retensi**")
        for poin in rekomendasi_bisnis(input_dict, peluang_churn, ambang_keputusan):
            st.markdown(f"- {poin}")
        st.markdown("</div>", unsafe_allow_html=True)

    # Expander fitur hasil preprocessing (berguna saat presentasi sidang)
    with st.expander("🔎 Lihat Fitur Hasil Preprocessing (Input ke Model)"):
        st.caption(
            f"Tabel berikut menampilkan {jumlah_fitur_encoded} fitur numerik dan hasil One-Hot Encoding yang diproses otomatis sebelum masuk ke model {nama_model}."
        )
        st.dataframe(X_siap, use_container_width=True, hide_index=True)


# ==============================================================================
# HALAMAN 2: BATCH CSV
# ==============================================================================
elif menu == "Batch CSV":
    st.markdown("### Prediksi Massal (Batch CSV)")
    st.caption(
        "Unggah file `.csv` berisi data beberapa pelanggan sekaligus untuk mendapatkan hasil prediksi dan tingkat risiko secara otomatis."
    )

    kolom_wajib = NUM_COLS + CAT_SMOTE_COLS
    contoh_df = pd.DataFrame(
        [
            {
                "Tenure": 1,
                "WarehouseToHome": 22,
                "NumberOfDeviceRegistered": 4,
                "SatisfactionScore": 2,
                "NumberOfAddress": 6,
                "DaySinceLastOrder": 14,
                "CashbackAmount": 120.0,
                "PreferedOrderCat": opsi_order_cat[0],
                "MaritalStatus": opsi_marital[0],
                "Complain": 1,
            },
            {
                "Tenure": 15,
                "WarehouseToHome": 10,
                "NumberOfDeviceRegistered": 3,
                "SatisfactionScore": 4,
                "NumberOfAddress": 2,
                "DaySinceLastOrder": 2,
                "CashbackAmount": 185.0,
                "PreferedOrderCat": opsi_order_cat[-1],
                "MaritalStatus": opsi_marital[-1],
                "Complain": 0,
            },
        ]
    )

    st.download_button(
        label="⬇️ Unduh Template CSV",
        data=contoh_df.to_csv(index=False).encode("utf-8"),
        file_name="template_batch_churn.csv",
        mime="text/csv",
    )

    file_csv = st.file_uploader("Pilih file CSV pelanggan", type=["csv"])

    if file_csv is not None:
        try:
            df_upload = pd.read_csv(file_csv)
            kolom_kurang = [k for k in kolom_wajib if k not in df_upload.columns]

            if kolom_kurang:
                st.error(f"Kolom wajib berikut tidak ditemukan di file CSV: {', '.join(kolom_kurang)}")
            else:
                X_batch = siapkan_fitur(df_upload, artefak_prep)
                prob_batch = model_aktif.predict_proba(X_batch)[:, 1]
                pred_batch = (prob_batch >= ambang_keputusan).astype(int)

                df_hasil = df_upload.copy()
                df_hasil["Churn_Probability_%"] = np.round(prob_batch * 100, 2)
                df_hasil["Prediction"] = np.where(pred_batch == 1, "Churn (1)", "Tidak Churn (0)")
                df_hasil["Risk_Level"] = [kategori_risiko(p, ambang_keputusan)[0] for p in prob_batch]

                total_data = len(df_hasil)
                total_churn = int(pred_batch.sum())
                total_aman = total_data - total_churn
                persen_churn = (total_churn / total_data * 100) if total_data > 0 else 0.0

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Pelanggan", f"{total_data:,}")
                m2.metric("Prediksi Aman (0)", f"{total_aman:,}")
                m3.metric("Prediksi Churn (1)", f"{total_churn:,}")
                m4.metric("Rasio Churn", f"{persen_churn:.1f}%")

                st.dataframe(
                    df_hasil.sort_values("Churn_Probability_%", ascending=False),
                    use_container_width=True,
                )

                st.download_button(
                    label="⬇️ Unduh Hasil Prediksi (CSV)",
                    data=df_hasil.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_batch_churn.csv",
                    mime="text/csv",
                    type="primary",
                )
        except Exception as err:
            st.error(f"Terjadi kesalahan saat memproses file CSV: {err}")


# ==============================================================================
# HALAMAN 3: MODEL OVERVIEW
# ==============================================================================
elif menu == "Model Overview":
    st.markdown("### Ringkasan Model & Evaluasi Penelitian")
    st.caption(
        "Ringkasan performa model terbaik hasil seleksi 5-Fold Stratified Cross-Validation pada 16 kombinasi algoritma dan teknik penanganan imbalanced data."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Algoritma Terbaik", nama_model)
    c2.metric("Teknik Resampling", skenario_model)
    c3.metric("Decision Threshold", f"{ambang_keputusan:.2f}")
    c4.metric("Jumlah Fitur Model", f"{jumlah_fitur_encoded} fitur")

    df_eval = muat_csv_opsional("revisi_evaluasi_final_test.csv")
    if df_eval is not None:
        st.markdown("#### Perbandingan Kinerja pada Test Set (20% Unseen Data)")
        st.dataframe(df_eval.round(4), use_container_width=True, hide_index=True)

    df_shap_global = muat_csv_opsional("revisi_shap_importance.csv")
    if df_shap_global is not None:
        st.markdown("#### Global Feature Importance (Mean |SHAP| pada Test Set)")
        top_global = df_shap_global.head(10).copy()

        col_tbl, col_plt = st.columns([1.1, 1.4], gap="large")
        with col_tbl:
            st.dataframe(top_global.round(5), use_container_width=True, hide_index=True)
        with col_plt:
            plt.close("all")
            fig_g, ax_g = plt.subplots(figsize=(6.5, 4.2))
            plot_df = top_global.iloc[::-1]
            ax_g.barh(plot_df["Fitur"], plot_df["Mean_Abs_SHAP"], color="#2563EB")
            ax_g.set_xlabel("Mean |SHAP Value|")
            ax_g.set_title(f"Top 10 Fitur Paling Berpengaruh ({nama_model} + {skenario_model})")
            ax_g.spines["top"].set_visible(False)
            ax_g.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig_g, use_container_width=True)
            plt.close(fig_g)