# -*- coding: utf-8 -*-
"""
Dashboard Prediksi Customer Churn E-Commerce
Disesuaikan dengan pipeline revisi:
- 4 algoritma x 4 skenario penanganan imbalanced data (16 eksperimen)
- model final dari 5-Fold Stratified CV
- preprocessing identik dengan notebook pelatihan
- SHAP lokal dan global
"""

from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st

# =============================================================================
# KONFIGURASI HALAMAN
# =============================================================================
st.set_page_config(
    page_title="Churn Predictor — E-Commerce Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model_final_churn.joblib"
DATA_PATH = ROOT / "data_ecommerce_customer_churn.csv"

NUM_COLS = [
    "Tenure", "WarehouseToHome", "NumberOfDeviceRegistered",
    "SatisfactionScore", "NumberOfAddress", "DaySinceLastOrder",
    "CashbackAmount",
]
CAT_SMOTE_COLS = ["PreferedOrderCat", "MaritalStatus", "Complain"]
OHE_COLS = ["PreferedOrderCat", "MaritalStatus"]
REQUIRED_COLS = NUM_COLS + CAT_SMOTE_COLS
GLOSSARY = [
("Tenure","Lama pelanggan terdaftar di platform (bulan)."),
("WarehouseToHome","Jarak rumah pelanggan ke warehouse/gudang pengiriman."),
("NumberOfDeviceRegistered","Jumlah perangkat yang terhubung dengan akun pelanggan."),
("PreferedOrderCat","Kategori produk yang paling sering dipilih pelanggan."),
("SatisfactionScore","Skor kepuasan pelanggan, dengan rentang 1 sampai 5."),
("MaritalStatus","Status pernikahan pelanggan."),
("NumberOfAddress","Jumlah alamat yang tersimpan pada akun pelanggan."),
("Complain","Penanda keluhan pelanggan (0 = tidak, 1 = ya)."),
("DaySinceLastOrder","Jumlah hari sejak pelanggan terakhir memesan."),
("CashbackAmount","Total cashback yang tercatat pada akun pelanggan."),
("Churn","Target penelitian: 1 = churn dan 0 = tidak churn. Bukan fitur input.")
]

# Hasil eksperimen 5-fold dari notebook revisi.
# Fallback ini dipakai jika file CSV hasil eksperimen belum diunggah ke GitHub.
RANKING_FALLBACK = pd.DataFrame([
    [1,"Random Forest","SMOTENC",1.0000,0.7137,0.0397,0.7130,0.7160,0.9063,0.9259,0.7463,0.0548,1.4214],
    [2,"Random Forest","Baseline",1.0000,0.6715,0.0624,0.8107,0.5751,0.9090,0.9355,0.7774,0.0568,0.8169],
    [3,"XGBoost","Class Weighting",0.8128,0.6681,0.0190,0.5806,0.7888,0.8723,0.9217,0.7470,0.0426,0.1147],
    [4,"XGBoost","SMOTENC",0.7969,0.6555,0.0342,0.6622,0.6503,0.8887,0.9041,0.7087,0.0454,0.2881],
    [5,"Random Forest","Random Undersampling",0.7460,0.6411,0.0151,0.5057,0.8781,0.8398,0.9116,0.6799,0.0558,0.5594],
    [6,"XGBoost","Baseline",0.8183,0.6408,0.0436,0.7673,0.5540,0.8994,0.9212,0.7462,0.0344,0.1880],
    [7,"Random Forest","Class Weighting",1.0000,0.6376,0.0453,0.8027,0.5306,0.9021,0.9335,0.7792,0.0556,0.6729],
    [8,"Decision Tree","Baseline",1.0000,0.6341,0.0488,0.6216,0.6501,0.8772,0.7858,0.4621,0.0564,0.0286],
    [9,"Decision Tree","Class Weighting",1.0000,0.6234,0.0313,0.6227,0.6244,0.8772,0.7754,0.4507,0.0328,0.0296],
    [10,"Decision Tree","SMOTENC",1.0000,0.6184,0.0533,0.5682,0.6808,0.8631,0.7897,0.4405,0.0545,0.2038],
    [11,"XGBoost","Random Undersampling",0.7112,0.6132,0.0200,0.4900,0.8218,0.8310,0.9063,0.6913,0.0417,0.0918],
    [12,"Logistic Regression","Class Weighting",0.5538,0.5445,0.0429,0.4143,0.7961,0.7836,0.8699,0.6534,0.0408,0.0916],
    [13,"Logistic Regression","SMOTENC",0.5535,0.5412,0.0389,0.4175,0.7726,0.7866,0.8608,0.6390,0.0298,0.1809],
    [14,"Decision Tree","Random Undersampling",0.6951,0.5380,0.0260,0.4069,0.7958,0.7767,0.7844,0.3572,0.0247,0.0372],
    [15,"Logistic Regression","Baseline",0.5513,0.5378,0.0341,0.7144,0.4320,0.8792,0.8690,0.6559,0.0408,0.1485],
    [16,"Logistic Regression","Random Undersampling",0.5472,0.5344,0.0262,0.4033,0.7937,0.7751,0.8637,0.6438,0.0319,0.0436],
], columns=[
    "Ranking","Model","Skenario","Train_F1_Mean","Valid_F1_Mean","Valid_F1_Std",
    "Precision_Mean","Recall_Mean","Accuracy_Mean","ROC_AUC_Mean","PR_AUC_Mean",
    "PR_AUC_Std","Waktu_detik"
])

EVAL_FALLBACK = pd.DataFrame([
    ["Random Forest","SMOTENC",0.9113,0.6960,0.8131,0.7500,0.9605,0.7859],
    ["Random Forest","Baseline",0.9159,0.7826,0.6729,0.7236,0.9604,0.7878],
], columns=["Model","Skenario","Accuracy","Precision","Recall","F1","ROC_AUC","PR_AUC"])

SHAP_FALLBACK = pd.DataFrame([
    ["Tenure",0.17795],
    ["Complain",0.08958],
    ["MaritalStatus_Single",0.04934],
    ["NumberOfAddress",0.04558],
    ["DaySinceLastOrder",0.04085],
    ["PreferedOrderCat_Mobile Phone",0.03796],
    ["SatisfactionScore",0.03320],
    ["WarehouseToHome",0.02930],
    ["CashbackAmount",0.02865],
    ["NumberOfDeviceRegistered",0.02767],
], columns=["Fitur","Mean_Abs_SHAP"])

# =============================================================================
# CSS - mempertahankan nuansa dashboard awal
# =============================================================================
st.markdown("""
<style>
.stApp { background-color: #F4F6F9; }
[data-testid="stSidebar"] { background-color: #1E293B; }
[data-testid="stSidebar"] * { color: #F8FAFC; }
[data-testid="stSidebar"] .stRadio label { font-size: .95rem; padding: 4px 0; }
.sidebar-card {
    background: #283548; border: 1px solid #334155; border-radius: 10px;
    padding: 12px 14px; margin-bottom: 10px;
}
.sidebar-label { font-size: .72rem; text-transform: uppercase; letter-spacing: .05em;
    color: #94A3B8 !important; margin-bottom: 3px; }
.sidebar-value { font-size: .95rem; font-weight: 700; color: #F8FAFC !important; }
.sidebar-sub { font-size: .79rem; color: #CBD5E1 !important; margin-top: 2px; }
.dashboard-card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
    padding: 18px 20px; box-shadow: 0 1px 3px rgba(15,23,42,.04); margin-bottom: 14px;
}
.group-title { font-size: .95rem; font-weight: 700; color: #1E293B;
    padding-bottom: 8px; margin-bottom: 12px; border-bottom: 2px solid #E2E8F0; }
.status-box-safe { background:#ECFDF5; border:1.5px solid #10B981; border-radius:12px;
    padding:24px 16px; text-align:center; min-height:155px; }
.status-box-risk { background:#FEF2F2; border:1.5px solid #EF4444; border-radius:12px;
    padding:24px 16px; text-align:center; min-height:155px; }
.status-caption { font-size:.76rem; font-weight:700; letter-spacing:.06em;
    color:#64748B; text-transform:uppercase; margin-bottom:8px; }
.status-title-safe { font-size:1.8rem; font-weight:800; color:#059669; margin:6px 0; }
.status-title-risk { font-size:1.55rem; font-weight:800; color:#DC2626; margin:6px 0; }
.status-desc { font-size:.85rem; color:#475569; margin-top:6px; }
.risk-pill-low { display:inline-block; background:#D1FAE5; color:#065F46;
    font-weight:700; font-size:.8rem; padding:4px 12px; border-radius:999px; }
.risk-pill-med { display:inline-block; background:#FEF3C7; color:#92400E;
    font-weight:700; font-size:.8rem; padding:4px 12px; border-radius:999px; }
.risk-pill-high { display:inline-block; background:#FEE2E2; color:#991B1B;
    font-weight:700; font-size:.8rem; padding:4px 12px; border-radius:999px; }
.small-note { color:#64748B; font-size:.82rem; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# LOAD ARTEFAK DAN FILE PENDUKUNG
# =============================================================================
@st.cache_resource
def load_model(path_string: str, modified_time: float):
    return joblib.load(path_string)

@st.cache_data
def load_optional_csv(path_string: str, modified_time: float):
    return pd.read_csv(path_string)

def optional_csv(filename: str, fallback: pd.DataFrame | None = None):
    path = ROOT / filename
    if path.exists():
        try:
            return load_optional_csv(str(path), path.stat().st_mtime)
        except Exception as exc:
            st.warning(f"File {filename} tidak dapat dibaca: {exc}")
    return fallback.copy() if fallback is not None else None

if not MODEL_PATH.exists():
    st.error(
        "File **model_final_churn.joblib** belum ditemukan. "
        "Unggah file model hasil notebook revisi ke folder utama repository GitHub."
    )
    st.info("File model tidak dapat dibuat hanya dari app.py. Gunakan artefak model yang dihasilkan notebook revisi.")
    st.stop()

try:
    paket = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    model_aktif = paket["model"]
    nama_model = paket["model_name"]
    skenario_model = paket["skenario"]
    ambang_keputusan = float(paket.get("threshold", 0.50))
    artefak_prep = paket["preprocessing"]
except Exception as exc:
    st.error(f"Gagal memuat model. Pastikan model_final_churn.joblib berasal dari notebook revisi: {exc}")
    st.stop()

missing_artifacts = [
    key for key in ["imp_num", "imp_cat", "ohe", "feature_names"]
    if key not in artefak_prep
]
if missing_artifacts:
    st.error(f"Artefak preprocessing tidak lengkap: {', '.join(missing_artifacts)}")
    st.stop()

try:
    opsi_order_cat = list(artefak_prep["ohe"].categories_[0])
    opsi_marital = list(artefak_prep["ohe"].categories_[1])
except Exception:
    st.error("Encoder kategori dalam model tidak sesuai dengan format notebook revisi.")
    st.stop()

jumlah_fitur_encoded = len(artefak_prep.get("feature_names", []))

# =============================================================================
# PREPROCESSING: HARUS SAMA DENGAN NOTEBOOK REVISI
# Catatan penting: WarehouseToHome=127 dipertahankan, tidak diubah menjadi missing.
# =============================================================================
def siapkan_fitur(df_raw: pd.DataFrame, artefak: dict) -> pd.DataFrame:
    data = df_raw.copy()
    missing = [c for c in REQUIRED_COLS if c not in data.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(missing)}")

    data["PreferedOrderCat"] = data["PreferedOrderCat"].replace({"Mobile": "Mobile Phone"})

    num_df = pd.DataFrame(
        artefak["imp_num"].transform(data[NUM_COLS]),
        columns=NUM_COLS, index=data.index
    )
    scaler = artefak.get("scaler")
    if scaler is not None:
        num_df = pd.DataFrame(
            scaler.transform(num_df), columns=NUM_COLS, index=data.index
        )

    cat_df = pd.DataFrame(
        artefak["imp_cat"].transform(data[CAT_SMOTE_COLS]),
        columns=CAT_SMOTE_COLS, index=data.index
    )
    cat_df["Complain"] = pd.to_numeric(cat_df["Complain"], errors="coerce").fillna(0).astype(int)

    ohe_df = pd.DataFrame(
        artefak["ohe"].transform(cat_df[OHE_COLS]),
        columns=artefak["ohe"].get_feature_names_out(OHE_COLS),
        index=data.index
    )

    result = pd.concat([
        num_df[NUM_COLS].astype(float).reset_index(drop=True),
        cat_df["Complain"].astype(int).rename("Complain").reset_index(drop=True),
        ohe_df.reset_index(drop=True)
    ], axis=1)

    feature_names = artefak.get("feature_names")
    if feature_names:
        result = result.reindex(columns=feature_names, fill_value=0)
    return result.astype(float)

def predict_probability(X: pd.DataFrame) -> np.ndarray:
    if not hasattr(model_aktif, "predict_proba"):
        raise RuntimeError("Model tidak menyediakan predict_proba; dashboard membutuhkan probabilitas churn.")
    probs = np.asarray(model_aktif.predict_proba(X))
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise RuntimeError("Output probabilitas model tidak memiliki kelas churn (1).")
    return probs[:, 1]

def risk_level(probability: float, threshold: float):
    if probability >= max(0.75, threshold):
        return "Tinggi", "risk-pill-high"
    if probability >= threshold:
        return "Sedang", "risk-pill-med"
    return "Rendah", "risk-pill-low"

# =============================================================================
# SHAP
# =============================================================================
@st.cache_resource
def get_tree_explainer(_model):
    return shap.TreeExplainer(_model)

def shap_for_one_row(X_one: pd.DataFrame):
    explainer = get_tree_explainer(model_aktif)
    raw_values = explainer.shap_values(X_one)

    if isinstance(raw_values, list):
        values = np.asarray(raw_values[1])[0]
        expected = np.asarray(explainer.expected_value).reshape(-1)
        base_value = float(expected[1] if len(expected) > 1 else expected[0])
    else:
        arr = np.asarray(raw_values)
        if arr.ndim == 3:
            # Format umum SHAP untuk classifier: sample x feature x class.
            values = arr[0, :, 1] if arr.shape[-1] > 1 else arr[0, :, 0]
            expected = np.asarray(explainer.expected_value).reshape(-1)
            base_value = float(expected[1] if len(expected) > 1 else expected[0])
        else:
            values = arr[0]
            expected = np.asarray(explainer.expected_value).reshape(-1)
            base_value = float(expected[0])

    explanation = shap.Explanation(
        values=np.asarray(values, dtype=float),
        base_values=base_value,
        data=X_one.iloc[0].to_numpy(dtype=float),
        feature_names=list(X_one.columns),
    )
    return explanation, np.asarray(values, dtype=float)

def display_waterfall(X_one: pd.DataFrame):
    exp, values = shap_for_one_row(X_one)
    fig = plt.figure(figsize=(8.0, 4.7))
    shap.plots.waterfall(exp, max_display=9, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8.0, 4.7)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    return values

# =============================================================================
# REKOMENDASI RETENSI
# =============================================================================
def retention_recommendations(customer: dict, probability: float, threshold: float, shap_values=None):
    """Aturan rekomendasi transparan berbasis kolom dataset dan temuan SHAP."""
    suggestions = []

    if customer["Complain"] == 1:
        suggestions.append((
            "Tindak lanjuti keluhan",
            "Pelanggan pernah menyampaikan keluhan. Hubungi pelanggan untuk memastikan kendalanya sudah ditangani.",
            "Complain"
        ))
    if pd.notna(customer["Tenure"]) and customer["Tenure"] <= 3:
        suggestions.append((
            "Bantu pelanggan baru",
            "Pelanggan masih baru. Bantu jika ada kendala saat belanja dan kenalkan promo atau keuntungan member yang tersedia.",
            "Tenure"
        ))
    if pd.notna(customer["DaySinceLastOrder"]) and customer["DaySinceLastOrder"] >= 7:
        suggestions.append((
            "Ajak pelanggan belanja kembali",
            "Pelanggan sudah lama tidak memesan. Kirim pengingat atau tawarkan voucher dan gratis ongkir sesuai promo yang tersedia.",
            "DaySinceLastOrder"
        ))
    if pd.notna(customer["SatisfactionScore"]) and customer["SatisfactionScore"] <= 2:
        suggestions.append((
            "Perbaiki pengalaman belanja",
            "Skor kepuasan pelanggan rendah. Tanyakan kendala saat belanja dan bantu selesaikan sebelum menawarkan promo.",
            "SatisfactionScore"
        ))
    if customer["PreferedOrderCat"] == "Mobile Phone":
        suggestions.append((
            "Tawarkan produk yang sesuai",
            "Pelanggan sering memilih kategori Mobile Phone. Tampilkan produk atau promo dari kategori ini.",
            "PreferedOrderCat_Mobile Phone"
        ))

    if not suggestions and probability >= threshold:
        suggestions.append((
            "Hubungi pelanggan dan cari tahu kebutuhannya",
            "Hasil prediksi menunjukkan pelanggan perlu diperhatikan. Cek faktor yang terlihat pada bagian penjelasan prediksi, lalu hubungi pelanggan untuk mengetahui kebutuhannya.",
            "SHAP"
        ))
    if not suggestions:
        suggestions.append((
            "Jaga pelanggan tetap nyaman",
            "Peluang churn masih rendah. Pertahankan kualitas layanan dan berikan info promo yang relevan.",
            "Retention"
        ))

    return suggestions

# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("## 🛒 Churn Predictor")
    st.caption("E-Commerce Customer Churn")
    st.markdown("---")
    menu = st.radio(
        "Menu Navigasi",
        ["Single Input", "Batch CSV", "Summary Model"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown(f"""
    <div class="sidebar-card">
      <div class="sidebar-label">Model Final</div>
      <div class="sidebar-value">{nama_model}</div>
      <div class="sidebar-sub">Metode: {skenario_model}</div>
    </div>
    <div class="sidebar-card">
      <div class="sidebar-label">Fitur Model</div>
      <div class="sidebar-value">10 fitur asli → {jumlah_fitur_encoded} fitur model</div>
      <div class="sidebar-sub">Informasi profil, transaksi, dan layanan</div>
    </div>
    <div class="sidebar-card">
      <div class="sidebar-label">Target Prediksi</div>
      <div class="sidebar-value">Churn / Tidak Churn</div>
      <div class="sidebar-sub">Berdasarkan model prediksi</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.caption("Gunakan hasil prediksi sebagai bahan pertimbangan saat menentukan tindak lanjut.")

# =============================================================================
# HALAMAN 1 — SINGLE INPUT
# =============================================================================
if menu == "Single Input":
    st.markdown("### Prediksi Customer Churn")
    st.caption(
        "Masukkan data pelanggan untuk melihat peluang churn, faktor yang memengaruhi hasil, dan saran tindak lanjut."
    )

    st.markdown("#### Kamus Variabel")
    st.caption("Arti variabel ada di daftar ini. Nama kolom tetap mengikuti dataset.")
    with st.container(border=True):
        st.dataframe(pd.DataFrame(GLOSSARY[:-1], columns=["Variabel", "Arti"]), use_container_width=True, hide_index=True)

    default_order = "Laptop & Accessory" if "Laptop & Accessory" in opsi_order_cat else opsi_order_cat[0]
    default_marital = "Married" if "Married" in opsi_marital else opsi_marital[0]
    defaults = {
        "in_tenure": 12, "in_order_cat": default_order, "in_marital": default_marital,
        "in_address": 3, "in_day_last": 3, "in_cashback": 165.0,
        "in_devices": 3, "in_satisfaction": 4, "in_complain": 0, "in_warehouse": 12,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    p1, p2, _ = st.columns([1.5, 1.7, 4.0])
    with p1:
        if st.button("Isi Contoh: Pelanggan Aktif", use_container_width=True):
            st.session_state.update(defaults)
            st.rerun()
    with p2:
        if st.button("Isi Contoh: Perlu Perhatian", use_container_width=True):
            st.session_state.update({
                "in_tenure": 1,
                "in_order_cat": "Mobile Phone" if "Mobile Phone" in opsi_order_cat else opsi_order_cat[0],
                "in_marital": "Single" if "Single" in opsi_marital else opsi_marital[0],
                "in_address": 6, "in_day_last": 14, "in_cashback": 120.0,
                "in_devices": 4, "in_satisfaction": 2, "in_complain": 1, "in_warehouse": 22,
            })
            st.rerun()

    with st.form("customer_input_form"):
        st.markdown("#### 📋 Data Pelanggan")
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.markdown('<div class="group-title">Profil Pelanggan</div>', unsafe_allow_html=True)
            st.caption("Lama pelanggan terdaftar, dalam bulan.")
            tenure = st.number_input("Tenure", min_value=0, max_value=72, step=1, key="in_tenure")
            st.caption("Kategori produk yang paling sering dipilih pelanggan.")
            order_cat = st.selectbox("PreferedOrderCat", options=opsi_order_cat, key="in_order_cat")
            st.caption("Status pernikahan pelanggan.")
            marital = st.selectbox("MaritalStatus", options=opsi_marital, key="in_marital")
            st.caption("Jumlah alamat yang tersimpan di akun pelanggan.")
            address = st.number_input("NumberOfAddress", min_value=1, max_value=30, step=1, key="in_address")
        with c2:
            st.markdown('<div class="group-title">Aktivitas & Transaksi</div>', unsafe_allow_html=True)
            st.caption("Jumlah hari sejak pelanggan terakhir kali memesan.")
            day_last = st.number_input("DaySinceLastOrder", min_value=0, max_value=60, step=1, key="in_day_last")
            st.caption("Total cashback yang dimiliki pelanggan.")
            cashback = st.number_input("CashbackAmount", min_value=0.0, max_value=1000.0, step=5.0, key="in_cashback")
            st.caption("Jumlah perangkat yang terhubung dengan akun pelanggan.")
            devices = st.number_input("NumberOfDeviceRegistered", min_value=1, max_value=15, step=1, key="in_devices")
        with c3:
            st.markdown('<div class="group-title">Kepuasan & Pengiriman</div>', unsafe_allow_html=True)
            st.caption("Penilaian kepuasan pelanggan dari 1 sampai 5.")
            satisfaction = st.slider("SatisfactionScore", min_value=1, max_value=5, key="in_satisfaction")
            st.caption("Apakah pelanggan pernah menyampaikan keluhan?")
            complain = st.radio("Complain", [0, 1],
                                format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)",
                                horizontal=True, key="in_complain")
            st.caption("Jarak antara rumah pelanggan dan gudang pengiriman.")
            warehouse = st.number_input(
                "WarehouseToHome", min_value=1, max_value=150, step=1, key="in_warehouse",
                help="Masukkan jarak sesuai data pelanggan."
            )
        submitted = st.form_submit_button("🔍 Prediksi Customer Churn", type="primary", use_container_width=True)

    customer = {
        "Tenure": float(tenure), "WarehouseToHome": float(warehouse),
        "NumberOfDeviceRegistered": int(devices), "SatisfactionScore": int(satisfaction),
        "NumberOfAddress": int(address), "DaySinceLastOrder": float(day_last),
        "CashbackAmount": float(cashback), "PreferedOrderCat": order_cat,
        "MaritalStatus": marital, "Complain": int(complain),
    }
    X_one = siapkan_fitur(pd.DataFrame([customer]), artefak_prep)
    try:
        prob_churn = float(predict_probability(X_one)[0])
        prob_safe = 1.0 - prob_churn
        prediction = int(prob_churn >= ambang_keputusan)
        risk, pill = risk_level(prob_churn, ambang_keputusan)
    except Exception as exc:
        st.error("Data belum bisa diproses. Periksa kembali isian pelanggan.")
        st.stop()

    st.markdown("---")
    st.markdown("#### Hasil Prediksi")
    r1, r2, r3 = st.columns([1.05, 1.15, 1.8], gap="medium")

    with r1:
        if prediction == 0:
            st.markdown("""
            <div class="status-box-safe">
              <div class="status-caption">Status Pelanggan</div>
              <div class="status-title-safe">AMAN</div>
              <div class="status-desc">Peluang churn pelanggan rendah.</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="status-box-risk">
              <div class="status-caption">Status Pelanggan</div>
              <div class="status-title-risk">PERLU PERHATIAN</div>
              <div class="status-desc">Pelanggan berisiko mengalami churn.</div>
            </div>""", unsafe_allow_html=True)

    with r2:
        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.markdown("**Probabilitas Prediksi**")
        st.write(f"🔴 **Churn:** `{prob_churn*100:.1f}%`")
        st.progress(float(np.clip(prob_churn, 0, 1)))
        st.write(f"🟢 **Tidak Churn:** `{prob_safe*100:.1f}%`")
        st.progress(float(np.clip(prob_safe, 0, 1)))
        st.markdown(f'<div style="margin-top:12px;">Tingkat risiko: <span class="{pill}">{risk}</span></div>',
                    unsafe_allow_html=True)
        st.caption("Persentase berdasarkan model yang digunakan.")
        st.markdown("</div>", unsafe_allow_html=True)

    with r3:
        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.markdown("**SHAP — Faktor yang Memengaruhi Prediksi**")
        try:
            shap_values_one = display_waterfall(X_one)
            st.caption("Faktor merah mendorong prediksi ke arah churn. Faktor biru mengarah ke tidak churn.")
        except Exception as exc:
            shap_values_one = None
            st.warning("Penjelasan faktor belum bisa ditampilkan untuk data ini.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
    st.markdown("**💡 Rekomendasi Tindakan Retensi**")
    recs = retention_recommendations(customer, prob_churn, ambang_keputusan, shap_values_one)
    for title, desc, basis in recs:
        st.markdown(f"**{title}**")
        st.markdown(f"- {desc}")
        
    st.caption("Pilih tindakan yang paling sesuai dengan kondisi pelanggan.")
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("🔎 Lihat Hasil Preprocessing"):
        st.caption(f"Data setelah preprocessing ({jumlah_fitur_encoded} fitur model).")
        st.dataframe(X_one, use_container_width=True, hide_index=True)
# =============================================================================
# HALAMAN 2 — BATCH CSV
# =============================================================================
elif menu == "Batch CSV":
    st.markdown("### Batch CSV")
    st.caption("Upload data beberapa pelanggan sekaligus untuk melihat hasil prediksi dan prioritas tindak lanjut.")
    template = pd.DataFrame([{
        "Tenure": 1, "WarehouseToHome": 22, "NumberOfDeviceRegistered": 4,
        "PreferedOrderCat": "Mobile Phone", "SatisfactionScore": 2,
        "MaritalStatus": "Single", "NumberOfAddress": 6, "Complain": 1,
        "DaySinceLastOrder": 14, "CashbackAmount": 120.0,
    }])
    st.download_button("⬇️ Unduh Template CSV", template.to_csv(index=False).encode("utf-8"),
                       "template_batch_churn.csv", "text/csv")
    st.caption("Gunakan nama kolom sesuai template. Kolom Churn boleh disertakan jika ingin membandingkan prediksi dengan label aktual.")
    uploaded = st.file_uploader("Upload file CSV", type=["csv"])
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            if batch.empty:
                st.warning("File CSV tidak berisi baris data.")
                st.stop()
            missing = [c for c in REQUIRED_COLS if c not in batch.columns]
            if missing:
                st.error(f"Kolom wajib belum tersedia: {', '.join(missing)}")
                st.stop()
            actual = None
            if "Churn" in batch.columns:
                actual = pd.to_numeric(batch["Churn"], errors="coerce")
                if actual.isna().any() or not actual.isin([0, 1]).all():
                    st.error("Kolom Churn harus berisi nilai 0 atau 1 saja.")
                    st.stop()
                actual = actual.astype(int)

            X_batch = siapkan_fitur(batch, artefak_prep)
            probs = predict_probability(X_batch)
            preds = (probs >= ambang_keputusan).astype(int)
            results = batch.copy()
            results.insert(0, "No", np.arange(1, len(results) + 1))
            results["Peluang_Churn_%"] = np.round(probs * 100, 2)
            results["Peluang_Tidak_Churn_%"] = np.round((1 - probs) * 100, 2)
            results["Prediksi"] = np.where(preds == 1, "Churn (1)", "Tidak Churn (0)")
            results["Tingkat_Risiko"] = [risk_level(float(p), ambang_keputusan)[0] for p in probs]
            actions = []
            for i, (_, row) in enumerate(batch.iterrows()):
                recs = retention_recommendations(row.to_dict(), float(probs[i]), ambang_keputusan)
                actions.append(" | ".join(r[0] for r in recs[:2]))
            results["Saran_Tindak_Lanjut"] = actions

            total = len(results)
            churn_count = int(preds.sum())
            safe_count = total - churn_count
            high_count = int((results["Tingkat_Risiko"] == "Tinggi").sum())
            medium_count = int((results["Tingkat_Risiko"] == "Sedang").sum())
            low_count = int((results["Tingkat_Risiko"] == "Rendah").sum())

            st.markdown("#### Ringkasan Hasil")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Pelanggan", f"{total:,}")
            m2.metric("Prediksi Churn", f"{churn_count:,}")
            m3.metric("Tidak Churn", f"{safe_count:,}")
            m4.metric("Rasio Churn", f"{churn_count / total * 100:.1f}%")
            r1, r2, r3 = st.columns(3)
            r1.metric("Risiko Tinggi", f"{high_count:,}")
            r2.metric("Risiko Sedang", f"{medium_count:,}")
            r3.metric("Risiko Rendah", f"{low_count:,}")

            st.markdown("#### Komposisi Prediksi")
            chart_col, info_col = st.columns([1.35, 1])
            with chart_col:
                plot_df = pd.DataFrame({"Status": ["Churn", "Tidak Churn"], "Jumlah": [churn_count, safe_count]})
                fig, ax = plt.subplots(figsize=(6.5, 3.5))
                ax.bar(plot_df["Status"], plot_df["Jumlah"])
                ax.set_ylabel("Jumlah pelanggan")
                ax.set_title("Hasil Prediksi Customer Churn")
                for i, v in enumerate(plot_df["Jumlah"]):
                    ax.text(i, v, f"{v:,}", ha="center", va="bottom")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            with info_col:
                risk_df = pd.DataFrame({
                    "Tingkat Risiko": ["Tinggi", "Sedang", "Rendah"],
                    "Jumlah": [high_count, medium_count, low_count],
                    "Persentase (%)": [high_count/total*100, medium_count/total*100, low_count/total*100]
                })
                st.dataframe(risk_df.round(2), use_container_width=True, hide_index=True)
                st.caption(f"Decision threshold: {ambang_keputusan:.2f}")

            if actual is not None:
                from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
                st.markdown("#### Perbandingan dengan Label Aktual")
                st.caption("Bagian ini muncul karena file yang diunggah memiliki kolom Churn.")
                e1, e2, e3, e4 = st.columns(4)
                e1.metric("Accuracy", f"{accuracy_score(actual, preds):.4f}")
                e2.metric("Precision", f"{precision_score(actual, preds, zero_division=0):.4f}")
                e3.metric("Recall", f"{recall_score(actual, preds, zero_division=0):.4f}")
                e4.metric("F1-Score", f"{f1_score(actual, preds, zero_division=0):.4f}")
                cm = confusion_matrix(actual, preds, labels=[0, 1])
                cm_df = pd.DataFrame(cm, index=["Aktual: Tidak Churn", "Aktual: Churn"],
                                     columns=["Prediksi: Tidak Churn", "Prediksi: Churn"])
                st.markdown("**Confusion Matrix**")
                st.dataframe(cm_df, use_container_width=True)
                st.caption("Metrik ini menggambarkan kecocokan prediksi pada file yang diunggah, bukan pengganti evaluasi test set penelitian.")

            st.markdown("#### Daftar Hasil Prediksi")
            sort_option = st.selectbox("Urutkan pelanggan",
                ["Peluang Churn tertinggi", "Risiko tinggi ke rendah", "Nomor data"], key="batch_sort")
            display_results = results.copy()
            if sort_option == "Peluang Churn tertinggi":
                display_results = display_results.sort_values("Peluang_Churn_%", ascending=False)
            elif sort_option == "Risiko tinggi ke rendah":
                risk_order = pd.Categorical(display_results["Tingkat_Risiko"], ["Tinggi", "Sedang", "Rendah"], ordered=True)
                display_results = display_results.assign(_risk=risk_order).sort_values(
                    ["_risk", "Peluang_Churn_%"], ascending=[True, False]).drop(columns="_risk")
            st.dataframe(display_results, use_container_width=True, hide_index=True, height=430)
            st.download_button("⬇️ Unduh Hasil Prediksi Lengkap (CSV)",
                results.to_csv(index=False).encode("utf-8-sig"),
                "hasil_prediksi_batch_churn.csv", "text/csv", type="primary")

            st.markdown("#### Prioritas Tindak Lanjut")
            priority = results[results["Prediksi"] == "Churn (1)"].sort_values("Peluang_Churn_%", ascending=False).head(10)
            if priority.empty:
                st.info("Tidak ada pelanggan yang melewati decision threshold pada file ini.")
            else:
                show_cols = [c for c in ["No", "Peluang_Churn_%", "Tingkat_Risiko", "Tenure", "Complain",
                    "DaySinceLastOrder", "SatisfactionScore", "Saran_Tindak_Lanjut"] if c in priority.columns]
                st.dataframe(priority[show_cols], use_container_width=True, hide_index=True)
            with st.expander("Kamus Variabel Batch CSV"):
                st.dataframe(pd.DataFrame(GLOSSARY, columns=["Variabel", "Arti"]), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"File belum bisa diproses: {exc}")


# =============================================================================
# HALAMAN 3 — MODEL OVERVIEW
# =============================================================================
elif menu == "Summary Model":
    st.markdown("### Summary Model")
    st.caption("Ringkasan model final, hasil pengujian, perbandingan eksperimen, dan faktor yang memengaruhi prediksi.")

    ranking = optional_csv("revisi_ranking_16_eksperimen_5fold_cv.csv", RANKING_FALLBACK)
    evaluation = optional_csv("revisi_evaluasi_final_test.csv", EVAL_FALLBACK)
    shap_global = optional_csv("revisi_shap_importance.csv", SHAP_FALLBACK)
    delta = optional_csv("revisi_delta_baseline_5fold_cv.csv")

    # Jika file CSV evaluasi/ranking ada, gunakan data dari file tersebut.
    best_cv = ranking.sort_values("Ranking").iloc[0] if "Ranking" in ranking.columns else ranking.iloc[0]
    best_test = evaluation[
        (evaluation["Model"].astype(str) == str(nama_model)) &
        (evaluation["Skenario"].astype(str) == str(skenario_model))
    ]
    test_row = best_test.iloc[0] if not best_test.empty else evaluation.iloc[0]

    st.markdown("#### Model Final")
    st.info(f"Model yang digunakan: **{nama_model}** dengan penanganan imbalanced data **{skenario_model}**. Model dipilih berdasarkan hasil 5-Fold Stratified Cross-Validation dan dievaluasi kembali pada test set.")

    a, b, c, d = st.columns(4)
    a.metric("Model", str(nama_model))
    b.metric("Imbalanced Data", str(skenario_model))
    c.metric("Test F1-Score", f"{float(test_row['F1']):.4f}")
    d.metric("Test ROC-AUC", f"{float(test_row['ROC_AUC']):.4f}")

    st.markdown("#### Ringkasan Pengujian")
    cv_rows = ranking[(ranking["Model"].astype(str) == str(nama_model)) &
                      (ranking["Skenario"].astype(str) == str(skenario_model))]
    if not cv_rows.empty:
        cv_row = cv_rows.iloc[0]
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Valid F1-Score (5-Fold)", f"{float(cv_row['Valid_F1_Mean']):.4f}")
        q2.metric("F1 Std. Dev.", f"{float(cv_row['Valid_F1_Std']):.4f}")
        q3.metric("Valid Recall", f"{float(cv_row['Recall_Mean']):.4f}")
        q4.metric("Valid PR-AUC", f"{float(cv_row['PR_AUC_Mean']):.4f}")
        st.caption(f"Rata-rata waktu eksperimen: {float(cv_row['Waktu_detik']):.3f} detik per fold.")
    with st.expander("Detail Model dan Pengaturan"):
        st.markdown(f"""
        - **Algoritma:** {nama_model}
        - **Penanganan imbalanced data:** {skenario_model}
        - **Decision threshold:** {ambang_keputusan:.2f}
        - **Jumlah fitur input:** {len(REQUIRED_COLS)}
        - **Jumlah fitur setelah encoding:** {jumlah_fitur_encoded}
        - **Validasi:** 5-Fold Stratified Cross-Validation
        - **Pembagian data:** Development 80% dan Test 20%
        - **Random state:** 42
        """)

    with st.expander("📖 Kamus Variabel"):
        st.dataframe(pd.DataFrame(GLOSSARY, columns=["Variabel", "Arti"]), use_container_width=True, hide_index=True)

    st.markdown("#### Hasil Evaluasi pada Test Set")
    st.dataframe(evaluation.round(4), use_container_width=True, hide_index=True)
    st.markdown("#### SMOTENC dibandingkan Baseline")
    if {"Model", "Skenario", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"}.issubset(evaluation.columns):
        st.dataframe(evaluation[["Skenario", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]].round(4),
                     use_container_width=True, hide_index=True)
        sm = evaluation[evaluation["Skenario"].astype(str) == "SMOTENC"]
        bs = evaluation[evaluation["Skenario"].astype(str) == "Baseline"]
        if not sm.empty and not bs.empty:
            sm, bs = sm.iloc[0], bs.iloc[0]
            st.caption(f"Pada test set, SMOTENC memiliki Recall {sm['Recall']:.4f} (Baseline {bs['Recall']:.4f}) dan F1-Score {sm['F1']:.4f} (Baseline {bs['F1']:.4f}). Precision SMOTENC {sm['Precision']:.4f}; Baseline {bs['Precision']:.4f}.")

    st.markdown("#### Perbandingan 16 Eksperimen (5-Fold CV)")
    st.dataframe(ranking.round(4), use_container_width=True, hide_index=True)
    if {"Model", "Skenario", "Valid_F1_Mean"}.issubset(ranking.columns):
        fig, ax = plt.subplots(figsize=(11, 4.8))
        pivot = ranking.pivot(index="Model", columns="Skenario", values="Valid_F1_Mean")
        order_models = [m for m in ["Random Forest", "XGBoost", "Decision Tree", "Logistic Regression"] if m in pivot.index]
        pivot = pivot.reindex(order_models)
        pivot.plot(kind="bar", ax=ax)
        ax.set_title("Perbandingan F1-Score Validasi 5-Fold")
        ax.set_ylabel("Mean F1-Score")
        ax.set_xlabel("")
        ax.set_ylim(0, 1)
        ax.legend(title="Skenario", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.xticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("#### Perbandingan dengan Baseline")
    if delta is None and {"Model", "Skenario", "Valid_F1_Mean", "Recall_Mean", "Precision_Mean", "PR_AUC_Mean"}.issubset(ranking.columns):
        base = ranking[ranking["Skenario"] == "Baseline"][
            ["Model", "Valid_F1_Mean", "Recall_Mean", "Precision_Mean", "PR_AUC_Mean"]
        ].rename(columns={
            "Valid_F1_Mean":"F1_Base", "Recall_Mean":"Recall_Base",
            "Precision_Mean":"Precision_Base", "PR_AUC_Mean":"PR_AUC_Base"
        })
        delta = ranking.merge(base, on="Model", how="left")
        delta["Delta_F1"] = delta["Valid_F1_Mean"] - delta["F1_Base"]
        delta["Delta_Recall"] = delta["Recall_Mean"] - delta["Recall_Base"]
        delta["Delta_Precision"] = delta["Precision_Mean"] - delta["Precision_Base"]
        delta["Delta_PR_AUC"] = delta["PR_AUC_Mean"] - delta["PR_AUC_Base"]
    if delta is not None:
        cols = [c for c in ["Model","Skenario","Delta_F1","Delta_Recall","Delta_Precision","Delta_PR_AUC"] if c in delta.columns]
        st.dataframe(delta[cols].round(4), use_container_width=True, hide_index=True)
    else:
        st.info("File revisi_delta_baseline_5fold_cv.csv belum tersedia.")

    st.markdown("#### Global Feature Importance (SHAP)")
    if {"Fitur", "Mean_Abs_SHAP"}.issubset(shap_global.columns):
        top = shap_global.sort_values("Mean_Abs_SHAP", ascending=False)
        left, right = st.columns([1.0, 1.35], gap="large")
        with left:
            st.dataframe(top.round(5), use_container_width=True, hide_index=True, height=420)
        with right:
            fig, ax = plt.subplots(figsize=(7, 4.6))
            chart = top.iloc[::-1]
            ax.barh(chart["Fitur"].astype(str), chart["Mean_Abs_SHAP"].astype(float))
            ax.set_xlabel("Mean |SHAP Value|")
            ax.set_title("Global Feature Importance — SHAP")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
    else:
        st.info("File revisi_shap_importance.csv belum tersedia.")

    st.markdown("#### Distribusi Target pada Dataset")
    source_path = ROOT / "data_ecommerce_customer_churn.csv"
    if source_path.exists():
        try:
            source_df = load_optional_csv(str(source_path), source_path.stat().st_mtime)
            if "Churn" in source_df.columns:
                dist = source_df["Churn"].value_counts().reindex([0, 1], fill_value=0)
                dist_df = pd.DataFrame({"Kelas": ["Tidak Churn (0)", "Churn (1)"],
                    "Jumlah": [int(dist.loc[0]), int(dist.loc[1])],
                    "Persentase (%)": [dist.loc[0]/len(source_df)*100, dist.loc[1]/len(source_df)*100]})
                z1, z2 = st.columns([1, 1.2])
                with z1:
                    st.dataframe(dist_df.round(2), use_container_width=True, hide_index=True)
                with z2:
                    fig, ax = plt.subplots(figsize=(5.5, 3.2))
                    ax.bar(dist_df["Kelas"], dist_df["Jumlah"])
                    ax.set_ylabel("Jumlah pelanggan")
                    ax.set_title("Distribusi Target")
                    plt.xticks(rotation=10)
                    plt.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
        except Exception:
            st.caption("Distribusi target tidak dapat dibaca dari file dataset.")
    else:
        st.caption("Unggah data_ecommerce_customer_churn.csv ke repository untuk menampilkan distribusi target.")

    st.markdown("#### Catatan Evaluasi")
    st.markdown("""
    - **SMOTENC** menjadi skenario dengan F1 validasi rata-rata tertinggi pada eksperimen ini untuk Random Forest (0,7137 ± 0,0397).
    - Pada test set, SMOTENC meningkatkan recall churn dibandingkan Random Forest Baseline (0,8131 vs. 0,6729), sementara precision lebih rendah (0,6960 vs. 0,7826).
    - ROC-AUC kedua model hampir sama (0,9605 vs. 0,9604). Karena itu, pemilihan skenario perlu mempertimbangkan konsekuensi false negative dan false positive, bukan accuracy saja.
    - Tenure dan Complain merupakan dua fitur dengan Mean |SHAP| terbesar pada hasil analisis global di notebook revisi.
    """)
    st.warning(
        "Catatan metodologis: Train F1 rata-rata Random Forest pada beberapa skenario mencapai 1,00, "
        "sedangkan F1 validasinya lebih rendah. Ini menunjukkan indikasi overfitting yang perlu dibahas "
        "sebagai keterbatasan, bukan disembunyikan."
    )

    with st.expander("📚 Referensi pendukung rekomendasi retensi"):
        st.markdown("""
        **1. Lubis, M. W., Pardede, D., & Daniel, I. (2026).** *Analisis Prediksi Retensi Pelanggan UMKM Menggunakan Algoritma Random Forest*. DSI: Jurnal Data Science Indonesia, 6(2). [https://doi.org/10.47709/dsi.v6i2.9531](https://doi.org/10.47709/dsi.v6i2.9531)

        Relevansi: penelitian retensi/churn pada data e-commerce mengidentifikasi Tenure dan Complain sebagai fitur penting. Digunakan sebagai dukungan konteks, bukan sebagai hasil model penelitian ini.

        **2. Henry, A. A., Arribathi, A. H., & Henderi. (2026).** *Hybrid Learning for Automated E-commerce Churn Prediction with XGBoost and SHAP*. MALCOM: Indonesian Journal of Machine Learning and Computer Science, 6(3), 1611–1622. [https://doi.org/10.57152/malcom.v6i3.2833](https://doi.org/10.57152/malcom.v6i3.2833)

        Relevansi: penelitian e-commerce menggabungkan K-Means/RFM, XGBoost, SMOTE, dan SHAP; menemukan durasi pengiriman serta skor ulasan sebagai faktor dominan. Kedua fitur tersebut tidak tersedia dalam dataset aplikasi ini sehingga tidak dijadikan pemicu rekomendasi individual.

        **3. Khan, M. I., et al. (2026).** *WPIS: Machine Learning-Driven E-Commerce Churn Prediction Integrating Technical Metrics and Information Quality for Strategic MIS Decision Support*. Information, 17, 886. [https://doi.org/10.3390/info17090886](https://doi.org/10.3390/info17090886)

        Relevansi: penelitian membahas customer service interactions, customer lifetime value, discount usage, dan cart abandonment. Variabel tersebut tidak ada pada dataset saat ini; dapat dipertimbangkan sebagai pengembangan fitur di penelitian lanjutan.
        """)
    st.caption(
        "Referensi digunakan untuk memberi konteks strategi retensi. Rekomendasi di dashboard tetap dibatasi "
        "pada fitur dataset saat ini dan pola hasil model/SHAP yang benar-benar tersedia."
    )

    with st.expander("ℹ️ Definisi metrik evaluasi"):
        st.markdown("""
        - **Accuracy:** proporsi seluruh prediksi yang benar.
        - **Precision:** proporsi prediksi churn yang benar-benar churn.
        - **Recall:** proporsi pelanggan churn aktual yang berhasil terdeteksi.
        - **F1-score:** rata-rata harmonik precision dan recall.
        - **ROC-AUC:** kemampuan model membedakan kelas churn dan tidak churn pada berbagai threshold.
        - **PR-AUC / Average Precision:** ringkasan precision-recall, informatif ketika kelas churn lebih sedikit.
        """)

# =============================================================================
# FOOTER
# =============================================================================
st.markdown("---")
st.caption("Customer Churn Prediction Dashboard · E-Commerce")
