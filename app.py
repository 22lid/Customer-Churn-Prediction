import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st

# --- Pengaturan Halaman ---
st.set_page_config(
    page_title="Prediksi Risiko Pelanggan Berhenti (Churn)",
    page_icon="🛒",
    layout="wide",
)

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

# Kamus label bahasa Indonesia agar grafik dan penjelasan mudah dipahami orang awam
LABEL_FITUR = {
    "Tenure": "Lama Berlangganan (bulan)",
    "WarehouseToHome": "Jarak Gudang ke Rumah (km)",
    "NumberOfDeviceRegistered": "Jumlah Perangkat Terdaftar",
    "SatisfactionScore": "Skor Kepuasan",
    "NumberOfAddress": "Jumlah Alamat Tersimpan",
    "DaySinceLastOrder": "Hari Sejak Pesanan Terakhir",
    "CashbackAmount": "Rata-rata Cashback",
    "Complain": "Riwayat Komplain",
}

LABEL_KATEGORI_ORDER = {
    "Laptop & Accessory": "Laptop & Aksesori",
    "Mobile Phone": "Ponsel (Mobile Phone)",
    "Fashion": "Fesyen",
    "Grocery": "Kebutuhan Harian (Grocery)",
    "Others": "Lainnya",
}

LABEL_STATUS_NIKAH = {
    "Single": "Belum Menikah",
    "Married": "Menikah",
    "Divorced": "Cerai",
}


def rapikan_nama_fitur(nama_asli: str) -> str:
    """Mengubah nama kolom teknis (termasuk hasil One-Hot Encoding) ke bahasa Indonesia."""
    if nama_asli in LABEL_FITUR:
        return LABEL_FITUR[nama_asli]
    if nama_asli.startswith("PreferedOrderCat_"):
        kat = nama_asli.replace("PreferedOrderCat_", "")
        return f"Kategori Favorit: {LABEL_KATEGORI_ORDER.get(kat, kat)}"
    if nama_asli.startswith("MaritalStatus_"):
        st_nikah = nama_asli.replace("MaritalStatus_", "")
        return f"Status: {LABEL_STATUS_NIKAH.get(st_nikah, st_nikah)}"
    return nama_asli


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
    """Menyamakan alur preprocessing persis seperti saat pelatihan di Colab."""
    data = df_raw.copy()

    # Pembersihan ringan sesuai aturan pelatihan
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

    # Pastikan urutan kolom 100% sama dengan saat training
    urutan_kolom = artefak.get("feature_names")
    if urutan_kolom:
        hasil = hasil.reindex(columns=urutan_kolom, fill_value=0)
    return hasil


def hitung_kontribusi_fitur(model, nama_model: str, X_satu_baris: pd.DataFrame) -> pd.DataFrame:
    """Menghitung besar pengaruh tiap fitur terhadap hasil prediksi 1 pelanggan."""
    if nama_model in ["Random Forest", "Decision Tree", "XGBoost"]:
        explainer = shap.TreeExplainer(model)
        shap_raw = explainer.shap_values(X_satu_baris)
        if isinstance(shap_raw, list):
            nilai = np.asarray(shap_raw[1])[0]
        elif np.ndim(shap_raw) == 3:
            nilai = shap_raw[0, :, 1]
        else:
            nilai = np.asarray(shap_raw)[0]
    else:
        # Kontribusi linier langsung bila model terbaik adalah Logistic Regression
        koef = np.ravel(model.coef_)
        nilai = koef * X_satu_baris.iloc[0].to_numpy(dtype=float)

    df_kontribusi = pd.DataFrame(
        {
            "Fitur_Asli": X_satu_baris.columns,
            "Fitur": [rapikan_nama_fitur(c) for c in X_satu_baris.columns],
            "Nilai_SHAP": nilai,
            "Abs_SHAP": np.abs(nilai),
        }
    ).sort_values("Abs_SHAP", ascending=False)
    return df_kontribusi


def buat_saran_tindakan(data_input: dict, peluang_churn: float, ambang: float) -> list[str]:
    """Menyusun rekomendasi langkah bisnis yang konkret berdasarkan profil pelanggan."""
    saran = []
    if data_input["Complain"] == 1:
        saran.append(
            "Pelanggan ini pernah mengajukan komplain. Prioritaskan tindak lanjut dari tim layanan pelanggan (CS) untuk memastikan kendalanya benar-benar tuntas."
        )
    if data_input["Tenure"] <= 3:
        saran.append(
            "Masa berlangganan masih tergolong baru. Berikan panduan belanja atau promo khusus pelanggan baru agar terbentuk kebiasaan bertransaksi."
        )
    if data_input["DaySinceLastOrder"] >= 10:
        saran.append(
            "Pelanggan sudah cukup lama tidak bertransaksi. Kirim pengingat melalui aplikasi atau voucher potongan ongkir untuk mendorong pesanan berikutnya."
        )
    if data_input["SatisfactionScore"] <= 2:
        saran.append(
            "Skor kepuasan rendah. Lakukan survei singkat atau tawarkan kompensasi ringan guna memperbaiki pengalaman belanjanya."
        )
    if not saran:
        if peluang_churn >= ambang:
            saran.append(
                "Risiko berhenti terdeteksi tinggi dari kombinasi perilaku belanjanya. Pertimbangkan pemberian penawaran retensi atau cashback terarah."
            )
        else:
            saran.append(
                "Kondisi pelanggan tergolong stabil. Pertahankan kualitas layanan dan masukkan ke program loyalitas reguler."
            )
    return saran


def label_risiko(peluang: float, ambang: float):
    if peluang >= max(0.75, ambang):
        return "Risiko Tinggi", "error"
    if peluang >= ambang:
        return "Risiko Menengah (Perlu Perhatian)", "warning"
    return "Risiko Rendah (Cenderung Bertahan)", "success"


# --- Muat Paket Model ---
paket = muat_model("model_final_churn.joblib")

st.title("🛒 Sistem Prediksi Pelanggan Berhenti (Customer Churn)")
st.write(
    "Aplikasi ini membantu memperkirakan apakah seorang pelanggan e-commerce berisiko berhenti bertransaksi, "
    "lengkap dengan faktor penyebab utamanya."
)

if paket is None:
    st.error(
        "File `model_final_churn.joblib` belum ditemukan di folder aplikasi. "
        "Pastikan file tersebut sudah diunggah ke repository GitHub sejajar dengan `app.py`."
    )
    st.stop()

model_aktif = paket["model"]
nama_model = paket["model_name"]
skenario_model = paket["skenario"]
ambang_keputusan = float(paket.get("threshold", 0.50))
artefak_prep = paket["preprocessing"]

# Ambil daftar kategori langsung dari encoder agar selalu sinkron dengan model
opsi_order_cat = list(artefak_prep["ohe"].categories_[0])
opsi_marital = list(artefak_prep["ohe"].categories_[1])

tab_tunggal, tab_massal, tab_info = st.tabs(
    ["🔍 Cek 1 Pelanggan", "📂 Cek Banyak Pelanggan (CSV)", "ℹ️ Tentang Model"]
)

# ==============================================================================
# TAB 1: PREDIKSI SATU PELANGGAN
# ==============================================================================
with tab_tunggal:
    st.subheader("Masukkan Data Pelanggan")
    st.caption("Isi profil singkat pelanggan di bawah ini, lalu tekan tombol cek untuk melihat hasil analisisnya.")

    with st.form("form_pelanggan"):
        col1, col2 = st.columns(2)

        with col1:
            tenure = st.number_input(
                "Lama Berlangganan (bulan)",
                min_value=0,
                max_value=72,
                value=6,
                help="Sudah berapa bulan pelanggan terdaftar di platform.",
            )
            day_since_last = st.number_input(
                "Jarak dari Pesanan Terakhir (hari)",
                min_value=0,
                max_value=60,
                value=4,
                help="Berapa hari yang lalu pelanggan terakhir kali berbelanja.",
            )
            cashback = st.number_input(
                "Rata-rata Cashback (USD)",
                min_value=0.0,
                max_value=500.0,
                value=150.0,
                step=5.0,
                help="Rata-rata nilai cashback yang diterima pelanggan.",
            )
            warehouse_dist = st.number_input(
                "Jarak Gudang ke Rumah (km)",
                min_value=1,
                max_value=100,
                value=14,
                help="Perkiraan jarak pengiriman dari gudang terdekat ke alamat pelanggan.",
            )
            satisfaction = st.slider(
                "Skor Kepuasan Pelanggan (1 = Sangat Tidak Puas, 5 = Sangat Puas)",
                min_value=1,
                max_value=5,
                value=3,
            )

        with col2:
            complain_pilihan = st.radio(
                "Pernah Mengajukan Komplain dalam Sebulan Terakhir?",
                options=[0, 1],
                format_func=lambda x: "Tidak Pernah" if x == 0 else "Ya, Pernah Komplain",
                horizontal=True,
            )
            order_cat = st.selectbox(
                "Kategori Belanja Favorit",
                options=opsi_order_cat,
                format_func=lambda x: LABEL_KATEGORI_ORDER.get(x, x),
            )
            marital_status = st.selectbox(
                "Status Pernikahan",
                options=opsi_marital,
                format_func=lambda x: LABEL_STATUS_NIKAH.get(x, x),
            )
            num_devices = st.number_input(
                "Jumlah Perangkat Terdaftar",
                min_value=1,
                max_value=10,
                value=3,
                help="Jumlah HP/laptop yang terhubung ke akun pelanggan.",
            )
            num_address = st.number_input(
                "Jumlah Alamat Tersimpan",
                min_value=1,
                max_value=25,
                value=3,
                help="Jumlah alamat pengiriman yang disimpan di akun.",
            )

        tombol_cek = st.form_submit_button("Cek Risiko Pelanggan", type="primary", use_container_width=True)

    if tombol_cek:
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
        prediksi = 1 if peluang_churn >= ambang_keputusan else 0
        teks_risiko, tipe_pesan = label_risiko(peluang_churn, ambang_keputusan)

        st.divider()
        st.subheader("Hasil Analisis Pelanggan")

        k1, k2, k3 = st.columns(3)
        k1.metric("Status Prediksi", "Berisiko Berhenti" if prediksi == 1 else "Cenderung Bertahan")
        k2.metric("Peluang Berhenti", f"{peluang_churn * 100:.1f}%")
        k3.metric("Peluang Bertahan", f"{(1 - peluang_churn) * 100:.1f}%")

        st.progress(min(max(peluang_churn, 0.0), 1.0))

        if tipe_pesan == "error":
            st.error(f"**{teks_risiko}** — Pelanggan ini sangat berpeluang berhenti bertransaksi. Sebaiknya segera ditindaklanjuti.")
        elif tipe_pesan == "warning":
            st.warning(f"**{teks_risiko}** — Peluang berhenti sudah melewati batas wajar ({ambang_keputusan*100:.0f}%). Perlu pemantauan atau penawaran retensi.")
        else:
            st.success(f"**{teks_risiko}** — Saat ini pelanggan tidak menunjukkan tanda kuat akan berhenti.")

        # --- Penjelasan Faktor Penyebab (SHAP) ---
        st.subheader("Kenapa Hasilnya Seperti Ini?")
        st.caption(
            "Grafik di bawah menunjukkan 6 faktor yang paling memengaruhi hasil prediksi pelanggan ini. "
            "Batang merah mendorong risiko berhenti naik, sedangkan batang biru membantu pelanggan tetap bertahan."
        )

        df_shap = hitung_kontribusi_fitur(model_aktif, nama_model, X_siap)
        top_shap = df_shap.head(6).iloc[::-1]

        fig, ax = plt.subplots(figsize=(8, 4))
        warna = ["#D9534F" if v > 0 else "#2E86AB" for v in top_shap["Nilai_SHAP"]]
        ax.barh(top_shap["Fitur"], top_shap["Nilai_SHAP"], color=warna)
        ax.axvline(0, color="#444444", linewidth=0.9)
        ax.set_xlabel("Arah Pengaruh (← Menahan Pelanggan | Meningkatkan Risiko Berhenti →)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Ringkasan teks ramah awam
        faktor_naik = df_shap[df_shap["Nilai_SHAP"] > 0].head(3)["Fitur"].tolist()
        faktor_turun = df_shap[df_shap["Nilai_SHAP"] < 0].head(3)["Fitur"].tolist()

        kol_a, kol_b = st.columns(2)
        with kol_a:
            st.markdown("**Faktor yang Menaikkan Risiko Berhenti:**")
            if faktor_naik:
                for f in faktor_naik:
                    st.write(f"- {f}")
            else:
                st.write("- Tidak ada faktor pendorong risiko yang menonjol.")
        with kol_b:
            st.markdown("**Faktor yang Menahan Pelanggan:**")
            if faktor_turun:
                for f in faktor_turun:
                    st.write(f"- {f}")
            else:
                st.write("- Tidak ada faktor penahan yang menonjol.")

        # Rekomendasi tindakan
        st.subheader("Saran Langkah Tindak Lanjut")
        for poin in buat_saran_tindakan(input_dict, peluang_churn, ambang_keputusan):
            st.write(f"- {poin}")


# ==============================================================================
# TAB 2: PREDIKSI MASSAL (UPLOAD CSV)
# ==============================================================================
with tab_massal:
    st.subheader("Cek Banyak Pelanggan Sekaligus")
    st.write(
        "Unggah file `.csv` berisi daftar pelanggan jika ingin memprediksi banyak data dalam satu kali proses. "
        "Pastikan nama kolomnya sesuai dengan contoh template di bawah."
    )

    kolom_wajib = NUM_COLS + CAT_SMOTE_COLS
    contoh_df = pd.DataFrame(
        [
            {
                "Tenure": 1,
                "WarehouseToHome": 18,
                "NumberOfDeviceRegistered": 4,
                "SatisfactionScore": 2,
                "NumberOfAddress": 5,
                "DaySinceLastOrder": 12,
                "CashbackAmount": 125.5,
                "PreferedOrderCat": opsi_order_cat[0],
                "MaritalStatus": opsi_marital[0],
                "Complain": 1,
            },
            {
                "Tenure": 18,
                "WarehouseToHome": 9,
                "NumberOfDeviceRegistered": 3,
                "SatisfactionScore": 4,
                "NumberOfAddress": 2,
                "DaySinceLastOrder": 2,
                "CashbackAmount": 190.0,
                "PreferedOrderCat": opsi_order_cat[-1],
                "MaritalStatus": opsi_marital[-1],
                "Complain": 0,
            },
        ]
    )

    st.download_button(
        label="⬇️ Unduh Contoh Template CSV",
        data=contoh_df.to_csv(index=False).encode("utf-8"),
        file_name="template_pelanggan_churn.csv",
        mime="text/csv",
    )

    file_csv = st.file_uploader("Unggah file CSV pelanggan", type=["csv"])

    if file_csv is not None:
        try:
            df_upload = pd.read_csv(file_csv)
            kolom_kurang = [k for k in kolom_wajib if k not in df_upload.columns]

            if kolom_kurang:
                st.error(f"Kolom berikut belum ada di file Anda: {', '.join(kolom_kurang)}")
            else:
                X_batch = siapkan_fitur(df_upload, artefak_prep)
                prob_batch = model_aktif.predict_proba(X_batch)[:, 1]
                pred_batch = (prob_batch >= ambang_keputusan).astype(int)

                df_hasil = df_upload.copy()
                df_hasil["Peluang_Churn_%"] = np.round(prob_batch * 100, 2)
                df_hasil["Prediksi"] = np.where(pred_batch == 1, "Berisiko Berhenti", "Cenderung Bertahan")
                df_hasil["Tingkat_Risiko"] = [label_risiko(p, ambang_keputusan)[0] for p in prob_batch]

                total_data = len(df_hasil)
                total_churn = int(pred_batch.sum())
                persen_churn = (total_churn / total_data * 100) if total_data > 0 else 0.0

                m1, m2, m3 = st.columns(3)
                m1.metric("Total Pelanggan Dicek", f"{total_data:,}")
                m2.metric("Terdeteksi Berisiko Berhenti", f"{total_churn:,}")
                m3.metric("Persentase Berisiko", f"{persen_churn:.1f}%")

                st.dataframe(
                    df_hasil.sort_values("Peluang_Churn_%", ascending=False),
                    use_container_width=True,
                )

                st.download_button(
                    label="⬇️ Unduh Hasil Prediksi (CSV)",
                    data=df_hasil.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_churn.csv",
                    mime="text/csv",
                    type="primary",
                )
        except Exception as err:
            st.error(f"Gagal membaca file CSV. Pastikan formatnya benar. Detail teknis: {err}")


# ==============================================================================
# TAB 3: TENTANG MODEL
# ==============================================================================
with tab_info:
    st.subheader("Informasi Model yang Digunakan")
    c1, c2, c3 = st.columns(3)
    c1.metric("Algoritma Terbaik", nama_model)
    c2.metric("Penanganan Data Tidak Seimbang", skenario_model)
    c3.metric("Batas Keputusan (Threshold)", f"{ambang_keputusan:.2f}")

    st.write(
        "Model ini dipilih dari perbandingan 16 kombinasi algoritma dan teknik penanganan data tidak seimbang "
        "menggunakan validasi silang 5-Fold, lalu diuji pada 20% data yang belum pernah dilihat model sebelumnya."
    )

    df_eval = muat_csv_opsional("revisi_evaluasi_final_test.csv")
    if df_eval is not None:
        st.markdown("#### Ringkasan Kinerja pada Data Uji")
        st.dataframe(df_eval.round(4), use_container_width=True, hide_index=True)

    df_shap_global = muat_csv_opsional("revisi_shap_importance.csv")
    if df_shap_global is not None:
        st.markdown("#### Faktor Paling Berpengaruh Secara Keseluruhan")
        df_tampil = df_shap_global.head(8).copy()
        df_tampil["Fitur"] = df_tampil["Fitur"].apply(rapikan_nama_fitur)
        df_tampil = df_tampil.rename(columns={"Mean_Abs_SHAP": "Rata-rata Pengaruh (|SHAP|)"})
        st.dataframe(df_tampil, use_container_width=True, hide_index=True)