import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from train_model import (
    BUNDLE_VERSION,
    DATA_PATH,
    BUNDLE_PATH,
    NUMERIC_COLS,
    CATEGORICAL_COLS,
    train_and_save,
    transform_features,
    extract_class1_shap,
    extract_class1_expected_value,
)

st.set_page_config(
    page_title="Dashboard Prediksi Customer Churn",
    page_icon="📊",
    layout="wide",
)

# Styling ringan & netral (aman untuk Light Mode maupun Dark Mode)
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .status-card {
        padding: 0.85rem 1.05rem;
        border-radius: 10px;
        border-left: 5px solid;
        margin-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Mapping nama fitur teknis -> bahasa ramah bisnis / non-IT
FEATURE_LABELS = {
    "Tenure": "Lama Berlangganan (Tenure)",
    "WarehouseToHome": "Jarak Gudang ke Rumah",
    "NumberOfDeviceRegistered": "Jumlah Perangkat Terdaftar",
    "SatisfactionScore": "Skor Kepuasan",
    "NumberOfAddress": "Jumlah Alamat Tersimpan",
    "Complain": "Riwayat Komplain",
    "DaySinceLastOrder": "Hari Sejak Order Terakhir",
    "CashbackAmount": "Jumlah Cashback",
    "MaritalStatus": "Status Pernikahan",
}


def _safe_num(val):
    """Konversi aman angka yang mungkin bernilai NaN/kosong pada CSV unggahan."""
    try:
        v = float(val)
        return None if np.isnan(v) else v
    except (TypeError, ValueError):
        return None


def format_feature_label(raw_name: str) -> str:
    if raw_name in FEATURE_LABELS:
        return FEATURE_LABELS[raw_name]
    if raw_name.startswith("PreferedOrderCat_"):
        cat = raw_name.replace("PreferedOrderCat_", "")
        return f"Kategori: {cat}"
    return raw_name


def format_actual_feature_value(raw_name: str, row_dict: dict) -> str:
    """Menampilkan nilai aktual pelanggan secara ringkas agar mudah dipahami non-IT."""
    if raw_name == "Complain":
        v = _safe_num(row_dict.get("Complain"))
        return "Ya" if v == 1 else "Tidak"
    if raw_name == "Tenure":
        v = _safe_num(row_dict.get("Tenure"))
        return f"{v:.0f} bln" if v is not None else "-"
    if raw_name == "WarehouseToHome":
        v = _safe_num(row_dict.get("WarehouseToHome"))
        return f"{v:.0f} km" if v is not None else "-"
    if raw_name == "DaySinceLastOrder":
        v = _safe_num(row_dict.get("DaySinceLastOrder"))
        return f"{v:.0f} hari" if v is not None else "-"
    if raw_name == "CashbackAmount":
        v = _safe_num(row_dict.get("CashbackAmount"))
        return f"${v:.0f}" if v is not None else "-"
    if raw_name == "SatisfactionScore":
        v = _safe_num(row_dict.get("SatisfactionScore"))
        return f"{int(round(v))}/5" if v is not None else "-"
    if raw_name in ("NumberOfDeviceRegistered", "NumberOfAddress"):
        v = _safe_num(row_dict.get(raw_name))
        return f"{int(round(v))}" if v is not None else "-"
    if raw_name == "MaritalStatus":
        return str(row_dict.get("MaritalStatus", "-"))
    if raw_name.startswith("PreferedOrderCat_"):
        cat = raw_name.replace("PreferedOrderCat_", "")
        return "Ya" if str(row_dict.get("PreferedOrderCat", "")) == cat else "Tidak"
    return "-"


@st.cache_resource
def load_bundle():
    if os.path.exists(BUNDLE_PATH):
        loaded = joblib.load(BUNDLE_PATH)
        if loaded.get("bundle_version") == BUNDLE_VERSION:
            return loaded
    with st.spinner("Menyiapkan & melatih model Random Forest + SMOTENC..."):
        return train_and_save()


@st.cache_resource
def load_shap_explainer(_model):
    return shap.TreeExplainer(_model)


@st.cache_data
def load_dataset():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None


def get_risk_level(prob: float, threshold: float):
    if prob >= max(threshold, 0.70):
        return "Risiko Tinggi", "#dc2626", "rgba(220, 38, 38, 0.12)"
    if prob >= threshold:
        return "Waspada (Menengah)", "#d97706", "rgba(217, 119, 6, 0.12)"
    return "Aman (Rendah)", "#16a34a", "rgba(22, 163, 74, 0.12)"


def generate_recommendations(row_dict: dict, prob: float, threshold: float):
    if prob < threshold:
        return [
            "Pertahankan kualitas layanan dan kirimkan program apresiasi/loyalitas secara berkala."
        ]

    recs = []
    comp = _safe_num(row_dict.get("Complain"))
    ten = _safe_num(row_dict.get("Tenure"))
    sat = _safe_num(row_dict.get("SatisfactionScore"))
    dslo = _safe_num(row_dict.get("DaySinceLastOrder"))
    cb = _safe_num(row_dict.get("CashbackAmount"))

    if comp == 1:
        recs.append("Prioritaskan tindak lanjut tim Customer Service untuk menyelesaikan keluhan pelanggan segera.")
    if ten is not None and ten <= 3:
        recs.append("Berikan program onboarding dan voucher khusus pelanggan baru (masa awal langganan paling rentan churn).")
    if sat is not None and sat <= 2:
        recs.append("Kirim survei singkat disertai voucher kompensasi untuk memulihkan kepuasan pelanggan.")
    if dslo is not None and dslo >= 7:
        recs.append("Aktifkan kampanye re-engagement melalui notifikasi/email personal dengan promo menarik.")
    if cb is not None and cb < 150:
        recs.append("Tawarkan tambahan cashback atau gratis ongkir pada transaksi berikutnya.")
    if not recs:
        recs.append("Berikan penawaran retensi personal sesuai kategori belanja favorit pelanggan.")
    return recs


def build_local_shap_narrative(local_df: pd.DataFrame, base_val: float, prob: float) -> str:
    """Merangkai narasi otomatis dari nilai SHAP (+ / -) dalam bahasa awam."""
    pos_df = local_df[local_df["SHAP"] > 0.005].sort_values("SHAP", ascending=False)
    neg_df = local_df[local_df["SHAP"] < -0.005].sort_values("SHAP", ascending=True)

    parts = [f"Peluang dasar awal model berada di **{base_val * 100:.1f}%**."]
    if not pos_df.empty:
        top_pos = [
            f"**{r['Label_Lengkap']}** (`{r['SHAP']:+.3f}`)"
            for _, r in pos_df.head(2).iterrows()
        ]
        parts.append(
            "Faktor utama yang **menaikkan risiko (+)** adalah " + " dan ".join(top_pos) + "."
        )
    if not neg_df.empty:
        top_neg = [
            f"**{r['Label_Lengkap']}** (`{r['SHAP']:+.3f}`)"
            for _, r in neg_df.head(2).iterrows()
        ]
        parts.append(
            "Sebaliknya, faktor yang **menahan pelanggan agar bertahan (-)** adalah "
            + " dan ".join(top_neg)
            + "."
        )
    parts.append(f"Hasil akhirnya, peluang churn pelanggan ini diprediksi sebesar **{prob * 100:.1f}%**.")
    return " ".join(parts)


def plot_local_shap_diverging(local_df: pd.DataFrame, base_val: float, prob: float):
    """Grafik diverging SHAP Lokal dengan tanda + dan - eksplisit & nilai aktual pelanggan."""
    top_df = (
        local_df.assign(Abs_SHAP=local_df["SHAP"].abs())
        .sort_values("Abs_SHAP", ascending=False)
        .head(8)
        .iloc[::-1]
    )

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    colors = ["#dc2626" if v > 0 else "#2563eb" for v in top_df["SHAP"]]
    bars = ax.barh(top_df["Label_Lengkap"], top_df["SHAP"], color=colors, height=0.62, edgecolor="none")

    max_abs = max(float(top_df["Abs_SHAP"].max()), 0.02)
    ax.set_xlim(-max_abs * 1.44, max_abs * 1.44)
    ax.axvline(0, color="#334155", linewidth=1.1)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)

    offset = max_abs * 0.04
    for bar, val in zip(bars, top_df["SHAP"]):
        if val >= 0:
            ax.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.3f}",
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold",
                color="#991b1b",
            )
        else:
            ax.text(
                val - offset,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.3f}",
                va="center",
                ha="right",
                fontsize=9,
                fontweight="bold",
                color="#1e40af",
            )

    ax.set_xlabel("Kontribusi SHAP   ( ← Menurunkan Risiko [-]   |   Menaikkan Risiko [+] → )", fontsize=9.3)
    ax.set_title(
        f"Kontribusi Faktor Individual  |  Base: {base_val * 100:.1f}%  →  Prediksi Akhir: {prob * 100:.1f}%",
        fontsize=10.5,
        fontweight="bold",
        pad=12,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_global_shap_diverging(global_df: pd.DataFrame):
    """Grafik Global SHAP +/- menampilkan rata-rata dorongan negatif (-) vs positif (+)."""
    top_df = global_df.head(10).copy()
    top_df["Label"] = top_df["Fitur"].apply(format_feature_label)
    top_df = top_df.iloc[::-1]

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    y_pos = np.arange(len(top_df))

    bars_neg = ax.barh(
        y_pos,
        top_df["Mean_Neg_SHAP"],
        color="#2563eb",
        height=0.6,
        alpha=0.88,
        label="Menurunkan Risiko (-)",
    )
    bars_pos = ax.barh(
        y_pos,
        top_df["Mean_Pos_SHAP"],
        color="#dc2626",
        height=0.6,
        alpha=0.88,
        label="Menaikkan Risiko (+)",
    )

    max_val = max(
        float(top_df["Mean_Pos_SHAP"].abs().max()),
        float(top_df["Mean_Neg_SHAP"].abs().max()),
        0.02,
    )
    ax.set_xlim(-max_val * 1.48, max_val * 1.48)
    ax.axvline(0, color="#334155", linewidth=1.1)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_df["Label"], fontsize=9)

    offset = max_val * 0.04
    for bar, val in zip(bars_neg, top_df["Mean_Neg_SHAP"]):
        if abs(val) > 0.0005:
            ax.text(
                val - offset,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.3f}",
                va="center",
                ha="right",
                fontsize=8.5,
                fontweight="bold",
                color="#1e40af",
            )
    for bar, val in zip(bars_pos, top_df["Mean_Pos_SHAP"]):
        if abs(val) > 0.0005:
            ax.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.3f}",
                va="center",
                ha="left",
                fontsize=8.5,
                fontweight="bold",
                color="#991b1b",
            )

    ax.set_xlabel("Rata-rata Dampak SHAP Negatif (-) vs Positif (+)", fontsize=9.2)
    ax.set_title("Kekuatan Dorongan Fitur Menahan (-) vs Memicu Churn (+)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_confusion_matrix_friendly(cm_arr: np.ndarray):
    """Confusion Matrix visual dengan label bahasa bisnis/awam."""
    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    im = ax.imshow(cm_arr, cmap="Blues", aspect="auto")

    total = max(int(cm_arr.sum()), 1)
    cell_titles = [
        ["Benar Aman\n(TN)", "Salah Alarm\n(FP)"],
        ["Churn Terlewat\n(FN)", "Churn Terdeteksi\n(TP)"],
    ]
    max_cell = max(int(cm_arr.max()), 1)

    for i in range(2):
        for j in range(2):
            val = int(cm_arr[i, j])
            pct = val / total * 100
            txt_color = "white" if val > max_cell * 0.55 else "#0f172a"
            ax.text(
                j,
                i,
                f"{val}\n({pct:.1f}%)\n{cell_titles[i][j]}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9.5,
                fontweight="bold",
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Prediksi: Aman (0)", "Prediksi: Churn (1)"], fontsize=9.5)
    ax.set_yticklabels(["Aktual: Aman (0)", "Aktual: Churn (1)"], fontsize=9.5)
    ax.set_title("Confusion Matrix (Data Uji)", fontsize=10.5, fontweight="bold", pad=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig


def plot_benchmark_heatmap(bench_df: pd.DataFrame, metric_col: str):
    """Heatmap 4 Algoritma x 4 Strategi untuk membandingkan 16 skenario pengujian."""
    algo_order = ["Random Forest", "XGBoost", "Decision Tree", "Logistic Regression"]
    strat_order = ["Baseline", "Class Weighting", "SMOTENC", "Random Undersampling"]

    pivot = bench_df.pivot(index="Algoritma", columns="Strategi", values=metric_col)
    pivot = pivot.reindex(index=algo_order, columns=strat_order)
    vals = pivot.values

    fig, ax = plt.subplots(figsize=(8.0, 3.9))
    im = ax.imshow(vals, cmap="YlGnBu", aspect="auto", vmin=max(0.35, float(vals.min()) - 0.05), vmax=1.0)

    best_val = float(np.nanmax(vals))
    mid_val = (float(np.nanmin(vals)) + 1.0) / 2.0

    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            is_best = abs(v - best_val) < 1e-6
            color = "white" if v >= mid_val else "#0f172a"
            label = f"{v:.4f}\n★ Terbaik" if is_best else f"{v:.4f}"
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color=color,
                fontsize=9.5,
                fontweight="bold" if is_best else "normal",
            )

    ax.set_xticks(range(len(strat_order)))
    ax.set_yticks(range(len(algo_order)))
    ax.set_xticklabels(strat_order, fontsize=9.5)
    ax.set_yticklabels(algo_order, fontsize=9.5)
    ax.set_title(
        f"Perbandingan 16 Skenario Pengujian — Metrik: {metric_col} (Validation Set)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    plt.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    plt.tight_layout()
    return fig


# ==================== LOAD ARTIFACTS ====================
bundle = load_bundle()
df_raw = load_dataset()
explainer = load_shap_explainer(bundle["model"])

# ==================== SIDEBAR NAVIGASI ====================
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

st.sidebar.divider()
threshold = st.sidebar.slider(
    "Ambang Batas (Threshold) Churn",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
    help="Pelanggan dengan probabilitas churn >= ambang batas akan diklasifikasikan sebagai Berisiko Churn.",
)
st.sidebar.caption(
    f"Pelanggan dengan peluang churn **≥ {threshold * 100:.0f}%** ditandai **Berisiko Churn**. "
    "Turunkan untuk menjaring lebih banyak risiko; naikkan agar lebih selektif."
)

ds_info = bundle.get("dataset_summary", {})
st.sidebar.divider()
st.sidebar.caption(
    f"**Info Penelitian**\n"
    f"• Data: {ds_info.get('total_rows', 3941):,} pelanggan (10 fitur)\n"
    f"• Pengujian: 16 skenario (4 model × 4 strategi)\n"
    f"• Evaluasi Final: Test Set ({ds_info.get('test_rows', 789)} data)"
)

# ==================== MENU 1: RINGKASAN DATA (EDA) ====================
if menu == "1. Ringkasan Data (EDA)":
    st.title("Ringkasan Data Pelanggan (EDA)")
    st.caption(
        "Gambaran utama karakteristik pelanggan e-commerce dan pola awal yang membedakan pelanggan bertahan vs berhenti (churn)."
    )

    if df_raw is None:
        st.warning(f"File dataset `{DATA_PATH}` tidak ditemukan di direktori aplikasi.")
    else:
        total_rows = len(df_raw)
        churn_count = int((df_raw["Churn"] == 1).sum())
        non_churn_count = total_rows - churn_count
        churn_rate = df_raw["Churn"].mean() * 100
        complain_rate = df_raw["Complain"].mean() * 100
        avg_cashback = df_raw["CashbackAmount"].mean()
        imbalance_ratio = non_churn_count / max(churn_count, 1)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Pelanggan", f"{total_rows:,}")
        c2.metric("Tingkat Churn", f"{churn_rate:.1f}%", f"{churn_count:,} pelanggan", delta_color="off")
        c3.metric("Pernah Komplain", f"{complain_rate:.1f}%")
        c4.metric("Rata-rata Cashback", f"${avg_cashback:,.2f}")

        st.info(
            f"**Mengapa perlu SMOTENC?** Data bersifat tidak seimbang (*imbalanced*) dengan rasio **{imbalance_ratio:.2f} : 1** "
            f"({100 - churn_rate:.1f}% bertahan vs {churn_rate:.1f}% churn). Tanpa penanganan khusus, model cenderung melewatkan pelanggan yang akan pergi."
        )

        tab_eda1, tab_eda2 = st.tabs(["Pola Utama Churn", "Kualitas & Sampel Data"])

        with tab_eda1:
            col_a, col_b = st.columns(2)

            with col_a:
                st.subheader("Proporsi Bertahan vs Churn")
                fig, ax = plt.subplots(figsize=(5.5, 3.6))
                sizes = [non_churn_count, churn_count]
                labels = [f"Bertahan\n({non_churn_count:,})", f"Churn\n({churn_count:,})"]
                colors = ["#2563eb", "#dc2626"]
                _, _, autotexts = ax.pie(
                    sizes,
                    labels=labels,
                    autopct="%1.1f%%",
                    startangle=90,
                    colors=colors,
                    pctdistance=0.75,
                    wedgeprops={"width": 0.44, "edgecolor": "white", "linewidth": 2},
                )
                for at in autotexts:
                    at.set_color("white")
                    at.set_fontweight("bold")
                ax.set_title("Distribusi Kelas Target", fontsize=10.5, fontweight="bold")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with col_b:
                st.subheader("Tingkat Churn Berdasarkan Komplain")
                comp_df = df_raw.groupby("Complain")["Churn"].mean() * 100
                fig, ax = plt.subplots(figsize=(5.5, 3.6))
                x_labels = ["Tidak Komplain", "Pernah Komplain"]
                y_vals = [float(comp_df.get(0, 0)), float(comp_df.get(1, 0))]
                bars = ax.bar(x_labels, y_vals, color=["#64748b", "#dc2626"], width=0.5)
                ax.set_ylabel("Persentase Churn (%)")
                ax.set_ylim(0, max(y_vals) * 1.28)
                ax.grid(axis="y", linestyle="--", alpha=0.35)
                ax.set_axisbelow(True)
                for bar, v in zip(bars, y_vals):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        v + 1.0,
                        f"{v:.1f}%",
                        ha="center",
                        fontweight="bold",
                        fontsize=10,
                    )
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.set_title("Pelanggan Komplain Jauh Lebih Rentan Churn", fontsize=10.5, fontweight="bold")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            col_c, col_d = st.columns(2)

            with col_c:
                st.subheader("Tingkat Churn per Kategori Pesanan")
                cat_df = (
                    df_raw.groupby("PreferedOrderCat")["Churn"].mean().sort_values(ascending=True) * 100
                )
                fig, ax = plt.subplots(figsize=(5.6, 3.8))
                bars = ax.barh(cat_df.index, cat_df.values, color="#0284c7", height=0.58)
                ax.set_xlim(0, float(cat_df.max()) * 1.25)
                ax.set_xlabel("Persentase Churn (%)")
                ax.grid(axis="x", linestyle="--", alpha=0.35)
                ax.set_axisbelow(True)
                for bar, v in zip(bars, cat_df.values):
                    ax.text(
                        v + 0.6,
                        bar.get_y() + bar.get_height() / 2,
                        f"{v:.1f}%",
                        va="center",
                        fontweight="bold",
                        fontsize=9,
                    )
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with col_d:
                st.subheader("Rata-rata Lama Langganan & Kepuasan")
                comp_num = df_raw.groupby("Churn")[["Tenure", "SatisfactionScore", "DaySinceLastOrder"]].mean()
                metrics_disp = pd.DataFrame(
                    {
                        "Indikator": [
                            "Lama Berlangganan (Bulan)",
                            "Skor Kepuasan (1–5)",
                            "Hari Sejak Order Terakhir",
                        ],
                        "Pelanggan Bertahan": [
                            round(float(comp_num.loc[0, "Tenure"]), 1),
                            round(float(comp_num.loc[0, "SatisfactionScore"]), 2),
                            round(float(comp_num.loc[0, "DaySinceLastOrder"]), 1),
                        ],
                        "Pelanggan Churn": [
                            round(float(comp_num.loc[1, "Tenure"]), 1),
                            round(float(comp_num.loc[1, "SatisfactionScore"]), 2),
                            round(float(comp_num.loc[1, "DaySinceLastOrder"]), 1),
                        ],
                    }
                )
                st.dataframe(metrics_disp, use_container_width=True, hide_index=True)
                st.caption(
                    "**Insight Cepat:** Pelanggan yang churn rata-rata memiliki masa langganan (*Tenure*) "
                    "jauh lebih pendek dibanding pelanggan yang bertahan, sehingga fase awal berlangganan menjadi titik paling kritis."
                )

        with tab_eda2:
            q1, q2 = st.columns(2)
            with q1:
                st.markdown("**Penanganan Nilai Kosong (Missing Values)**")
                miss_series = df_raw[NUMERIC_COLS + CATEGORICAL_COLS].isna().sum()
                miss_df = miss_series[miss_series > 0].reset_index()
                miss_df.columns = ["Kolom", "Jumlah Kosong"]
                if not miss_df.empty:
                    miss_df["Persentase"] = (miss_df["Jumlah Kosong"] / len(df_raw) * 100).map(lambda x: f"{x:.1f}%")
                    miss_df["Penanganan"] = "Imputasi Median (khusus data train)"
                    st.dataframe(miss_df, use_container_width=True, hide_index=True)
                else:
                    st.success("Tidak ditemukan nilai kosong pada fitur.")
            with q2:
                st.markdown("**Catatan Metodologi Kualitas Data**")
                dup_cnt = int(df_raw.duplicated().sum())
                st.write(
                    f"- Total baris data: **{len(df_raw):,}** dengan **10 fitur prediktor** (8 numerik, 2 kategorikal).\n"
                    f"- Ditemukan **{dup_cnt} baris duplikat identik** yang tetap dipertahankan sesuai protokol penelitian agar konsisten dengan benchmark awal.\n"
                    f"- Seluruh preprocessing (imputasi, encoding, dan SMOTENC) hanya di-fit pada data latih untuk mencegah *data leakage*."
                )

            st.markdown("**Sampel 15 Baris Pertama Dataset**")
            st.dataframe(df_raw.head(15), use_container_width=True)

# ==================== MENU 2: PREDIKSI INDIVIDUAL + SHAP ====================
elif menu == "2. Prediksi Individual + SHAP":
    st.title("Prediksi Churn Individual & Analisis SHAP (+/-)")
    st.caption(
        "Masukkan profil seorang pelanggan untuk melihat peluang churn, faktor pendorong (+) dan penahan (-), serta rekomendasi tindakan."
    )

    ui = bundle["ui_defaults"]
    stats = ui["numeric_stats"]
    marital_opts = ui["marital_options"]
    order_opts = ui["order_cat_options"]

    def _safe_opt(target, options):
        return target if target in options else options[0]

    default_profile = {
        "in_tenure": float(stats["Tenure"]["median"]),
        "in_wth": float(stats["WarehouseToHome"]["median"]),
        "in_dev": int(round(stats["NumberOfDeviceRegistered"]["median"])),
        "in_sat": int(round(stats["SatisfactionScore"]["median"])),
        "in_addr": int(round(stats["NumberOfAddress"]["median"])),
        "in_comp": 0,
        "in_dslo": float(stats["DaySinceLastOrder"]["median"]),
        "in_cb": float(stats["CashbackAmount"]["median"]),
        "in_mar": _safe_opt("Married", marital_opts),
        "in_cat": _safe_opt("Laptop & Accessory", order_opts),
    }

    high_risk_profile = {
        "in_tenure": 1.0,
        "in_wth": 25.0,
        "in_dev": 4,
        "in_sat": 2,
        "in_addr": 6,
        "in_comp": 1,
        "in_dslo": 2.0,
        "in_cb": 125.0,
        "in_mar": _safe_opt("Single", marital_opts),
        "in_cat": _safe_opt("Mobile Phone", order_opts),
    }

    safe_profile = {
        "in_tenure": 18.0,
        "in_wth": 9.0,
        "in_dev": 3,
        "in_sat": 4,
        "in_addr": 2,
        "in_comp": 0,
        "in_dslo": 4.0,
        "in_cb": 210.0,
        "in_mar": _safe_opt("Married", marital_opts),
        "in_cat": _safe_opt("Grocery", order_opts),
    }

    for k, v in default_profile.items():
        if k not in st.session_state:
            st.session_state[k] = v

    def apply_preset(preset_dict):
        for k, v in preset_dict.items():
            st.session_state[k] = v

    # Tombol Preset Demo Cepat
    p1, p2, p3, _ = st.columns([1.2, 1.2, 1.1, 2.0])
    p1.button("Contoh Risiko Tinggi", on_click=apply_preset, args=(high_risk_profile,), use_container_width=True)
    p2.button("Contoh Pelanggan Aman", on_click=apply_preset, args=(safe_profile,), use_container_width=True)
    p3.button("Reset Default", on_click=apply_preset, args=(default_profile,), use_container_width=True)

    with st.form("individual_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            tenure = st.number_input("Lama Berlangganan — Tenure (Bulan)", min_value=0.0, max_value=100.0, step=1.0, key="in_tenure")
            warehouse_to_home = st.number_input("Jarak Gudang ke Rumah (km)", min_value=0.0, max_value=200.0, step=1.0, key="in_wth")
            num_devices = st.number_input("Jumlah Perangkat Terdaftar", min_value=1, max_value=20, step=1, key="in_dev")
            satisfaction = st.slider("Skor Kepuasan (1 = Sangat Rendah, 5 = Sangat Puas)", min_value=1, max_value=5, key="in_sat")
        with c2:
            num_address = st.number_input("Jumlah Alamat Tersimpan", min_value=1, max_value=30, step=1, key="in_addr")
            complain = st.selectbox(
                "Pernah Mengajukan Komplain?",
                options=[0, 1],
                format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)",
                key="in_comp",
            )
            days_last_order = st.number_input("Hari Sejak Order Terakhir", min_value=0.0, max_value=100.0, step=1.0, key="in_dslo")
        with c3:
            cashback = st.number_input("Jumlah Cashback ($)", min_value=0.0, max_value=1000.0, step=5.0, key="in_cb")
            marital_status = st.selectbox("Status Pernikahan", options=marital_opts, key="in_mar")
            prefered_cat = st.selectbox("Kategori Pesanan Favorit", options=order_opts, key="in_cat")

        submitted = st.form_submit_button("Prediksi & Jelaskan Faktor SHAP", type="primary", use_container_width=True)

    if submitted:
        st.session_state["last_individual_input"] = {
            "Tenure": tenure,
            "WarehouseToHome": warehouse_to_home,
            "NumberOfDeviceRegistered": num_devices,
            "SatisfactionScore": satisfaction,
            "NumberOfAddress": num_address,
            "Complain": complain,
            "DaySinceLastOrder": days_last_order,
            "CashbackAmount": cashback,
            "MaritalStatus": marital_status,
            "PreferedOrderCat": prefered_cat,
        }

    if "last_individual_input" in st.session_state:
        row_dict = st.session_state["last_individual_input"]
        input_df = pd.DataFrame([row_dict])

        X_proc = transform_features(
            input_df,
            bundle["num_imp"],
            bundle["cat_imp"],
            bundle["ord_enc"],
            bundle["col_transformer"],
        )
        prob = float(bundle["model"].predict_proba(X_proc)[0, 1])
        pred = 1 if prob >= threshold else 0
        risk_label, risk_color, risk_bg = get_risk_level(prob, threshold)

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Peluang Churn", f"{prob * 100:.1f}%")
        m2.metric("Keputusan Model", "BERISIKO CHURN" if pred == 1 else "AMAN (BERTAHAN)")
        with m3:
            st.markdown(
                f"<div class='status-card' style='border-left-color:{risk_color}; background:{risk_bg};'>"
                f"<div style='font-size:0.85rem; opacity:0.85;'>Kategori Risiko (Threshold {threshold * 100:.0f}%)</div>"
                f"<div style='font-size:1.25rem; font-weight:700; color:{risk_color};'>{risk_label}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.progress(min(max(prob, 0.0), 1.0))

        # Hitung SHAP lokal
        sv = extract_class1_shap(explainer.shap_values(X_proc))[0]
        base_val = extract_class1_expected_value(explainer.expected_value)

        readable_names = [format_feature_label(f) for f in bundle["feature_names"]]
        actual_vals = [format_actual_feature_value(f, row_dict) for f in bundle["feature_names"]]
        label_lengkap = [f"{rn} = {av}" for rn, av in zip(readable_names, actual_vals)]

        local_df = pd.DataFrame(
            {
                "Fitur_Teknis": bundle["feature_names"],
                "Fitur": readable_names,
                "Nilai_Pelanggan": actual_vals,
                "Label_Lengkap": label_lengkap,
                "SHAP": sv,
            }
        )

        # Ringkasan Narasi Bahasa Awam
        st.info(build_local_shap_narrative(local_df, base_val, prob))

        col_shap, col_rec = st.columns([1.65, 1.0])

        with col_shap:
            st.subheader("Penjelasan SHAP Individual (+/-)")
            t_bar, t_wf, t_tbl = st.tabs(
                ["Grafik Kontribusi (+/-)", "Waterfall Plot (Detail)", "Tabel Angka SHAP"]
            )

            with t_bar:
                fig_div = plot_local_shap_diverging(local_df, base_val, prob)
                st.pyplot(fig_div)
                plt.close(fig_div)
                st.caption(
                    "**Cara membaca:** Batang **merah ke kanan (+)** mendorong peluang churn naik; "
                    "batang **biru ke kiri (-)** membantu menahan pelanggan agar tetap bertahan."
                )

            with t_wf:
                try:
                    exp = shap.Explanation(
                        values=np.asarray(sv, dtype=float),
                        base_values=float(base_val),
                        data=np.round(np.asarray(X_proc[0], dtype=float), 2),
                        feature_names=readable_names,
                    )
                    plt.close("all")
                    fig_wf = plt.figure(figsize=(8.0, 4.8))
                    shap.plots.waterfall(exp, max_display=9, show=False)
                    fig_wf = plt.gcf()
                    plt.tight_layout()
                    st.pyplot(fig_wf)
                    plt.close(fig_wf)
                    st.caption(
                        "SHAP Waterfall menunjukkan alur kumulatif dari rata-rata dasar **E[f(X)]** di bawah "
                        "hingga nilai prediksi akhir **f(x)** di puncak."
                    )
                except Exception as exc:
                    st.warning(f"Waterfall plot tidak dapat dirender pada versi SHAP saat ini ({exc}).")

            with t_tbl:
                tbl_disp = (
                    local_df.assign(Abs=local_df["SHAP"].abs())
                    .sort_values("Abs", ascending=False)
                    .head(10)
                    .copy()
                )
                tbl_disp["Kontribusi_SHAP"] = tbl_disp["SHAP"].map(lambda x: f"{x:+.4f}")
                tbl_disp["Arah_Dampak"] = tbl_disp["SHAP"].map(
                    lambda x: "▲ Menaikkan Risiko (+)" if x > 0 else "▼ Menurunkan Risiko (-)"
                )
                st.dataframe(
                    tbl_disp[["Fitur", "Nilai_Pelanggan", "Kontribusi_SHAP", "Arah_Dampak"]],
                    use_container_width=True,
                    hide_index=True,
                )

        with col_rec:
            st.subheader("Rekomendasi Tindakan")
            recs = generate_recommendations(row_dict, prob, threshold)
            for idx, r in enumerate(recs, 1):
                st.markdown(f"**{idx}.** {r}")

            st.divider()
            st.caption(
                "**Catatan Interpretasi:** Nilai SHAP menjelaskan kontribusi setiap fitur terhadap keputusan model, "
                "bukan pembuktian hubungan sebab-akibat langsung."
            )

# ==================== MENU 3: PREDIKSI MASSAL (CSV) ====================
elif menu == "3. Prediksi Massal (CSV)":
    st.title("Prediksi Churn Massal (Upload CSV)")
    st.caption(
        "Unggah data banyak pelanggan sekaligus untuk mendapatkan prioritas risiko churn dan saran tindak lanjut otomatis."
    )

    required_cols = NUMERIC_COLS + CATEGORICAL_COLS
    sample_template = pd.DataFrame(
        [
            {
                "Tenure": 1, "WarehouseToHome": 26, "NumberOfDeviceRegistered": 4,
                "SatisfactionScore": 2, "NumberOfAddress": 6, "Complain": 1,
                "DaySinceLastOrder": 2, "CashbackAmount": 125.0,
                "MaritalStatus": "Single", "PreferedOrderCat": "Mobile Phone",
            },
            {
                "Tenure": 6, "WarehouseToHome": 14, "NumberOfDeviceRegistered": 3,
                "SatisfactionScore": 3, "NumberOfAddress": 3, "Complain": 0,
                "DaySinceLastOrder": 8, "CashbackAmount": 148.0,
                "MaritalStatus": "Divorced", "PreferedOrderCat": "Fashion",
            },
            {
                "Tenure": 19, "WarehouseToHome": 9, "NumberOfDeviceRegistered": 3,
                "SatisfactionScore": 5, "NumberOfAddress": 2, "Complain": 0,
                "DaySinceLastOrder": 3, "CashbackAmount": 215.0,
                "MaritalStatus": "Married", "PreferedOrderCat": "Laptop & Accessory",
            },
        ]
    )

    col_dl, col_info = st.columns([1.2, 2.5])
    with col_dl:
        st.download_button(
            "Unduh Template CSV (3 Contoh)",
            data=sample_template.to_csv(index=False).encode("utf-8"),
            file_name="template_pelanggan_churn.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_info:
        st.caption(f"Kolom wajib: `{', '.join(required_cols)}`")

    uploaded = st.file_uploader("Upload file CSV pelanggan", type=["csv"])

    if uploaded is not None:
        df_up = pd.read_csv(uploaded)
        missing_cols = [c for c in required_cols if c not in df_up.columns]
        if missing_cols:
            st.error(f"Kolom berikut tidak ditemukan di file CSV: **{missing_cols}**")
        else:
            X_batch = transform_features(
                df_up,
                bundle["num_imp"],
                bundle["cat_imp"],
                bundle["ord_enc"],
                bundle["col_transformer"],
            )
            probs = bundle["model"].predict_proba(X_batch)[:, 1]
            preds = (probs >= threshold).astype(int)

            risks = [get_risk_level(float(p), threshold)[0] for p in probs]
            primary_actions = [
                generate_recommendations(df_up.iloc[i].to_dict(), float(probs[i]), threshold)[0]
                for i in range(len(df_up))
            ]

            res_df = df_up.copy()
            res_df["Probabilitas_Churn (%)"] = np.round(probs * 100, 1)
            res_df["Prediksi_Churn"] = np.where(preds == 1, "Berisiko Churn", "Aman")
            res_df["Kategori_Risiko"] = risks
            res_df["Saran_Tindakan_Utama"] = primary_actions

            n_total = len(res_df)
            n_churn = int(preds.sum())
            n_high = int(sum(r == "Risiko Tinggi" for r in risks))
            avg_prob = float(probs.mean() * 100)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Pelanggan", f"{n_total:,}")
            k2.metric("Berisiko Churn", f"{n_churn:,}", f"{n_churn / max(n_total, 1) * 100:.1f}%", delta_color="off")
            k3.metric("Risiko Tinggi", f"{n_high:,}")
            k4.metric("Rata-rata Peluang Churn", f"{avg_prob:.1f}%")

            # Grafik distribusi kategori risiko
            risk_order = ["Aman (Rendah)", "Waspada (Menengah)", "Risiko Tinggi"]
            risk_counts = [sum(r == label for r in risks) for label in risk_order]
            fig, ax = plt.subplots(figsize=(7.5, 2.3))
            bars = ax.barh(risk_order, risk_counts, color=["#16a34a", "#d97706", "#dc2626"], height=0.55)
            ax.set_xlim(0, max(risk_counts + [1]) * 1.2)
            ax.set_xlabel("Jumlah Pelanggan")
            ax.set_title("Ringkasan Distribusi Risiko Batch", fontsize=10, fontweight="bold")
            for bar, v in zip(bars, risk_counts):
                ax.text(
                    v + max(risk_counts + [1]) * 0.02,
                    bar.get_y() + bar.get_height() / 2,
                    f"{v:,}",
                    va="center",
                    fontweight="bold",
                )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            # Filter tampilan tabel
            filter_opt = st.selectbox(
                "Tampilkan pelanggan:",
                ["Semua Pelanggan", "Hanya Berisiko Churn", "Hanya Risiko Tinggi"],
            )
            view_df = res_df.sort_values("Probabilitas_Churn (%)", ascending=False)
            if filter_opt == "Hanya Berisiko Churn":
                view_df = view_df[view_df["Prediksi_Churn"] == "Berisiko Churn"]
            elif filter_opt == "Hanya Risiko Tinggi":
                view_df = view_df[view_df["Kategori_Risiko"] == "Risiko Tinggi"]

            st.dataframe(view_df, use_container_width=True, hide_index=True)

            st.download_button(
                "Unduh Seluruh Hasil Prediksi (CSV)",
                data=res_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_churn.csv",
                mime="text/csv",
                type="primary",
            )

# ==================== MENU 4: PERFORMA MODEL, PENGUJIAN & SHAP GLOBAL ====================
elif menu == "4. Performa Model & SHAP Global":
    st.title("Hasil Pengujian Model & Analisis SHAP Global")
    st.caption(
        "Ringkasan performa model terbaik pada data uji, perbandingan seluruh 16 skenario pengujian, serta faktor risiko global (+ / -)."
    )

    tab_final, tab_all16, tab_shap_g = st.tabs(
        [
            "1. Evaluasi Model Akhir (Test Set)",
            "2. Hasil Seluruh Pengujian (16 Skenario)",
            "3. SHAP Global (Pola + / -)",
        ]
    )

    # ---------- TAB 1: EVALUASI MODEL AKHIR (TEST SET) ----------
    with tab_final:
        mode_thresh = st.radio(
            "Pilih mode evaluasi pada Held-out Test Set (789 data):",
            [
                "Hasil Resmi Penelitian (Threshold = 0.50)",
                f"Simulasi Threshold Sidebar (Threshold = {threshold:.2f})",
            ],
            horizontal=True,
        )

        m_official = bundle["metrics"]
        if mode_thresh.startswith("Hasil Resmi"):
            eval_acc = m_official["Accuracy"]
            eval_prec = m_official["Precision"]
            eval_rec = m_official["Recall"]
            eval_f1 = m_official["F1"]
            cm_arr = np.array(bundle["confusion_matrix"])
        else:
            y_t = bundle["y_test"]
            y_p = (bundle["y_prob_test"] >= threshold).astype(int)
            eval_acc = float(accuracy_score(y_t, y_p))
            eval_prec = float(precision_score(y_t, y_p, zero_division=0))
            eval_rec = float(recall_score(y_t, y_p, zero_division=0))
            eval_f1 = float(f1_score(y_t, y_p, zero_division=0))
            cm_arr = confusion_matrix(y_t, y_p)

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Accuracy", f"{eval_acc * 100:.2f}%")
        c2.metric("Precision", f"{eval_prec * 100:.2f}%")
        c3.metric("Recall", f"{eval_rec * 100:.2f}%")
        c4.metric("F1-Score", f"{eval_f1 * 100:.2f}%")
        c5.metric("ROC-AUC", f"{m_official['ROC_AUC']:.4f}")
        c6.metric("PR-AUC", f"{m_official['PR_AUC']:.4f}")

        st.caption(
            "**Model Terbaik:** Random Forest + SMOTENC dilatih ulang pada 80% data (3.152 pelanggan) "
            "dan diuji sekali pada 20% data uji terpisah (789 pelanggan: 654 bertahan, 135 churn)."
        )

        col_cm, col_curve = st.columns([1.05, 1.15])
        with col_cm:
            fig_cm = plot_confusion_matrix_friendly(cm_arr)
            st.pyplot(fig_cm)
            plt.close(fig_cm)

        with col_curve:
            roc_d = bundle["roc_curve"]
            pr_d = bundle["pr_curve"]
            fig_c, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.8))

            ax1.plot(roc_d["fpr"], roc_d["tpr"], color="#2563eb", lw=2.2, label=f"AUC = {m_official['ROC_AUC']:.4f}")
            ax1.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", lw=1)
            ax1.set_title("Kurva ROC", fontsize=10, fontweight="bold")
            ax1.set_xlabel("False Positive Rate")
            ax1.set_ylabel("True Positive Rate")
            ax1.legend(loc="lower right", fontsize=8.5)
            ax1.grid(alpha=0.3)

            ax2.plot(pr_d["recall"], pr_d["precision"], color="#dc2626", lw=2.2, label=f"AP = {m_official['PR_AUC']:.4f}")
            ax2.set_title("Kurva Precision-Recall", fontsize=10, fontweight="bold")
            ax2.set_xlabel("Recall")
            ax2.set_ylabel("Precision")
            ax2.legend(loc="lower left", fontsize=8.5)
            ax2.grid(alpha=0.3)

            plt.tight_layout()
            st.pyplot(fig_c)
            plt.close(fig_c)

        with st.expander("Panduan Singkat Membaca Metrik Evaluasi (Untuk Non-IT)"):
            st.markdown(
                """
                - **Accuracy:** Persentase seluruh tebakan model yang benar (baik pelanggan aman maupun churn).
                - **Precision:** Dari semua pelanggan yang ditandai *Berisiko Churn*, berapa persen yang benar-benar churn (semakin tinggi berarti semakin sedikit salah alarm/pemborosan promo).
                - **Recall:** Dari semua pelanggan yang benar-benar churn, berapa persen yang berhasil ditangkap model (semakin tinggi berarti semakin sedikit pelanggan yang terlewat).
                - **F1-Score:** Nilai keseimbangan antara *Precision* dan *Recall* — metrik utama untuk memilih model terbaik pada data tidak seimbang.
                - **ROC-AUC & PR-AUC:** Mengukur kemampuan model membedakan pelanggan churn dan aman di seluruh ambang batas (semakin mendekati 1.0 semakin baik).
                """
            )

    # ---------- TAB 2: HASIL SELURUH PENGUJIAN (16 SKENARIO) ----------
    with tab_all16:
        bench_df = bundle["benchmark_results"].copy()

        b1, b2 = st.columns(2)
        with b1:
            st.success(
                "**Pemenang Terbaik & Seimbang (F1-Score Tertinggi)**\n\n"
                "**Random Forest + SMOTENC** — F1-Score **0.8014** | Recall **82.22%** | Precision **78.17%**.\n\n"
                "*Ideal untuk kampanye retensi dengan anggaran terbatas karena tepat sasaran dan tangkapan tinggi.*"
            )
        with b2:
            st.info(
                "**Deteksi Churn Maksimal (Recall Tertinggi)**\n\n"
                "**Random Forest + Random Undersampling** — Recall **90.37%** | Precision **58.65%** | F1 **0.7114**.\n\n"
                "*Cocok hanya jika biaya outreach sangat murah sehingga salah alarm tidak menjadi masalah.*"
            )

        col_sel, col_note = st.columns([1.2, 2.2])
        with col_sel:
            selected_metric = st.selectbox(
                "Pilih metrik untuk grafik perbandingan 16 skenario:",
                ["F1", "Recall", "Precision", "ROC_AUC", "PR_AUC", "Accuracy"],
                index=0,
            )
        with col_note:
            st.caption(
                "Seluruh 16 kombinasi (4 Algoritma × 4 Strategi Imbalanced Data) dievaluasi pada **Validation Set (788 pelanggan)** "
                "dengan protokol split stratifikasi 60/20/20 yang identik."
            )

        fig_hm = plot_benchmark_heatmap(bench_df, selected_metric)
        st.pyplot(fig_hm)
        plt.close(fig_hm)

        st.subheader("Tabel Lengkap 16 Hasil Pengujian (Validation Set)")
        f1_col, f2_col = st.columns(2)
        with f1_col:
            alg_filter = st.multiselect(
                "Filter Algoritma:",
                options=bench_df["Algoritma"].unique().tolist(),
                default=bench_df["Algoritma"].unique().tolist(),
            )
        with f2_col:
            str_filter = st.multiselect(
                "Filter Strategi:",
                options=bench_df["Strategi"].unique().tolist(),
                default=bench_df["Strategi"].unique().tolist(),
            )

        filtered_bench = bench_df[
            bench_df["Algoritma"].isin(alg_filter) & bench_df["Strategi"].isin(str_filter)
        ].sort_values("F1", ascending=False)

        def _highlight_winner(row):
            if row["Algoritma"] == "Random Forest" and row["Strategi"] == "SMOTENC":
                return ["background-color: rgba(22, 163, 74, 0.18); font-weight: bold"] * len(row)
            return [""] * len(row)

        styled_bench = (
            filtered_bench.style.apply(_highlight_winner, axis=1)
            .format(
                {
                    "Accuracy": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1": "{:.4f}",
                    "ROC_AUC": "{:.4f}",
                    "PR_AUC": "{:.4f}",
                }
            )
        )
        st.dataframe(styled_bench, use_container_width=True, hide_index=True)

    # ---------- TAB 3: SHAP GLOBAL (POLA + / -) ----------
    with tab_shap_g:
        st.markdown(
            "Analisis **SHAP Global** menunjukkan fitur apa yang paling dominan memengaruhi prediksi model di seluruh pelanggan, "
            "sekaligus memperlihatkan **arah pengaruhnya: tanda `+` menaikkan risiko churn, tanda `-` menurunkan risiko churn**."
        )

        global_df = bundle["global_shap"].copy()
        col_g1, col_g2 = st.columns([1.05, 1.05])

        with col_g1:
            st.subheader("Rata-rata Dampak Negatif (-) vs Positif (+)")
            fig_gd = plot_global_shap_diverging(global_df)
            st.pyplot(fig_gd)
            plt.close(fig_gd)
            st.caption(
                "Batang **merah (+)** menunjukkan seberapa kuat fitur mendorong risiko naik saat kondisinya berisiko; "
                "batang **biru (-)** menunjukkan seberapa kuat fitur menahan pelanggan saat kondisinya baik."
            )

        with col_g2:
            st.subheader("SHAP Beeswarm Plot (Sebaran Global)")
            try:
                readable_all = [format_feature_label(f) for f in bundle["feature_names"]]
                X_bee_df = pd.DataFrame(bundle["global_shap_X"], columns=readable_all)
                plt.close("all")
                shap.summary_plot(
                    bundle["global_shap_values"],
                    X_bee_df,
                    max_display=10,
                    show=False,
                    plot_size=(7.4, 5.0),
                )
                fig_bee = plt.gcf()
                ax_bee = plt.gca()
                ax_bee.set_xlabel("Nilai SHAP ( ← Menurunkan Risiko [-]  |  Menaikkan Risiko [+] → )", fontsize=9)
                plt.tight_layout()
                st.pyplot(fig_bee)
                plt.close(fig_bee)
                st.caption(
                    "Setiap titik = 1 pelanggan. Warna **merah** berarti nilai fitur tinggi, **biru** berarti nilai fitur rendah."
                )
            except Exception as exc:
                st.warning(f"SHAP Beeswarm tidak dapat dirender pada lingkungan saat ini ({exc}).")

        st.subheader("Ringkasan Faktor Risiko Utama (Bahasa Bisnis)")
        top_disp = global_df.head(8).copy()
        top_disp["Fitur_Tampil"] = top_disp["Fitur"].apply(format_feature_label)
        top_disp["Kekuatan_Mean_SHAP"] = top_disp["Mean_abs_SHAP"].map(lambda x: f"{x:.4f}")
        top_disp["Rata2_Dorongan_Positif"] = top_disp["Mean_Pos_SHAP"].map(lambda x: f"{x:+.4f}")
        top_disp["Rata2_Penahan_Negatif"] = top_disp["Mean_Neg_SHAP"].map(lambda x: f"{x:+.4f}")

        st.dataframe(
            top_disp[
                [
                    "Fitur_Tampil",
                    "Kekuatan_Mean_SHAP",
                    "Rata2_Dorongan_Positif",
                    "Rata2_Penahan_Negatif",
                    "Arah_Pengaruh",
                ]
            ].rename(
                columns={
                    "Fitur_Tampil": "Fitur",
                    "Kekuatan_Mean_SHAP": "Pengaruh Total (|SHAP|)",
                    "Rata2_Dorongan_Positif": "Dorongan Risiko (+)",
                    "Rata2_Penahan_Negatif": "Penahan Risiko (-)",
                    "Arah_Pengaruh": "Interpretasi Singkat",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "**Ringkasan Eksekutif:** Masa langganan yang masih pendek (*Tenure*), riwayat komplain (*Complain*), "
            "jumlah cashback, serta pola alamat dan jarak pengiriman merupakan pendorong prediksi churn terkuat. "
            "Nilai SHAP merepresentasikan kontribusi prediktif pada model, bukan hubungan sebab-akibat langsung."
        )