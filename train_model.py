import os
import warnings
import joblib
import numpy as np
import pandas as pd
import shap

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
from imblearn.over_sampling import SMOTENC

warnings.filterwarnings("ignore")

BUNDLE_VERSION = "2.0"
DATA_PATH = "data_ecommerce_customer_churn.csv"
ARTIFACT_DIR = "artifacts"
BUNDLE_PATH = os.path.join(ARTIFACT_DIR, "churn_model_bundle.joblib")

TARGET = "Churn"
SEED = 42
NUMERIC_COLS = [
    "Tenure",
    "WarehouseToHome",
    "NumberOfDeviceRegistered",
    "SatisfactionScore",
    "NumberOfAddress",
    "Complain",
    "DaySinceLastOrder",
    "CashbackAmount",
]
CATEGORICAL_COLS = ["MaritalStatus", "PreferedOrderCat"]
LABEL_COLS = ["MaritalStatus"]
OHE_COLS = ["PreferedOrderCat"]

# Hasil eksperimen terverifikasi dari 16 skenario pengujian pada Validation Set (788 data)
# sesuai protokol penelitian (4 Algoritma x 4 Strategi Class-Imbalance, split stratifikasi 60/20/20, SEED=42)
EXPERIMENT_BENCHMARK = [
    {"Algoritma": "Random Forest", "Strategi": "Baseline", "Accuracy": 0.9277, "Precision": 0.8250, "Recall": 0.7333, "F1": 0.7765, "ROC_AUC": 0.9609, "PR_AUC": 0.8664},
    {"Algoritma": "Random Forest", "Strategi": "Class Weighting", "Accuracy": 0.9315, "Precision": 0.8584, "Recall": 0.7185, "F1": 0.7823, "ROC_AUC": 0.9609, "PR_AUC": 0.8613},
    {"Algoritma": "Random Forest", "Strategi": "SMOTENC", "Accuracy": 0.9302, "Precision": 0.7817, "Recall": 0.8222, "F1": 0.8014, "ROC_AUC": 0.9600, "PR_AUC": 0.8621},
    {"Algoritma": "Random Forest", "Strategi": "Random Undersampling", "Accuracy": 0.8744, "Precision": 0.5865, "Recall": 0.9037, "F1": 0.7114, "ROC_AUC": 0.9401, "PR_AUC": 0.7774},
    {"Algoritma": "Decision Tree", "Strategi": "Baseline", "Accuracy": 0.8985, "Precision": 0.7037, "Recall": 0.7037, "F1": 0.7037, "ROC_AUC": 0.8212, "PR_AUC": 0.5460},
    {"Algoritma": "Decision Tree", "Strategi": "Class Weighting", "Accuracy": 0.9023, "Precision": 0.7197, "Recall": 0.7037, "F1": 0.7116, "ROC_AUC": 0.8235, "PR_AUC": 0.5572},
    {"Algoritma": "Decision Tree", "Strategi": "SMOTENC", "Accuracy": 0.9124, "Precision": 0.7324, "Recall": 0.7704, "F1": 0.7509, "ROC_AUC": 0.8561, "PR_AUC": 0.6036},
    {"Algoritma": "Decision Tree", "Strategi": "Random Undersampling", "Accuracy": 0.7944, "Precision": 0.4475, "Recall": 0.8519, "F1": 0.5867, "ROC_AUC": 0.8172, "PR_AUC": 0.4066},
    {"Algoritma": "XGBoost", "Strategi": "Baseline", "Accuracy": 0.9137, "Precision": 0.7913, "Recall": 0.6741, "F1": 0.7280, "ROC_AUC": 0.9448, "PR_AUC": 0.8160},
    {"Algoritma": "XGBoost", "Strategi": "Class Weighting", "Accuracy": 0.8921, "Precision": 0.6359, "Recall": 0.8667, "F1": 0.7335, "ROC_AUC": 0.9447, "PR_AUC": 0.8148},
    {"Algoritma": "XGBoost", "Strategi": "SMOTENC", "Accuracy": 0.9036, "Precision": 0.7092, "Recall": 0.7407, "F1": 0.7246, "ROC_AUC": 0.9402, "PR_AUC": 0.7947},
    {"Algoritma": "XGBoost", "Strategi": "Random Undersampling", "Accuracy": 0.8680, "Precision": 0.5756, "Recall": 0.8741, "F1": 0.6941, "ROC_AUC": 0.9356, "PR_AUC": 0.7718},
    {"Algoritma": "Logistic Regression", "Strategi": "Baseline", "Accuracy": 0.8693, "Precision": 0.6860, "Recall": 0.4370, "F1": 0.5339, "ROC_AUC": 0.8898, "PR_AUC": 0.6623},
    {"Algoritma": "Logistic Regression", "Strategi": "Class Weighting", "Accuracy": 0.7906, "Precision": 0.4395, "Recall": 0.8074, "F1": 0.5692, "ROC_AUC": 0.8890, "PR_AUC": 0.6508},
    {"Algoritma": "Logistic Regression", "Strategi": "SMOTENC", "Accuracy": 0.7957, "Precision": 0.4463, "Recall": 0.8000, "F1": 0.5729, "ROC_AUC": 0.8891, "PR_AUC": 0.6591},
    {"Algoritma": "Logistic Regression", "Strategi": "Random Undersampling", "Accuracy": 0.7893, "Precision": 0.4372, "Recall": 0.8000, "F1": 0.5654, "ROC_AUC": 0.8850, "PR_AUC": 0.6513},
]


def make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def extract_class1_shap(shap_vals):
    """Menyamakan format output SHAP lintas versi (list vs 3D array) menjadi array 2D kelas 1."""
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[1], dtype=float)
    else:
        arr = np.asarray(shap_vals, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def extract_class1_expected_value(expected_val):
    """Mengambil base value (expected_value) kelas 1 secara aman lintas versi SHAP."""
    arr = np.asarray(expected_val, dtype=float).ravel()
    if arr.size >= 2:
        return float(arr[1])
    return float(arr[0])


def transform_features(df_raw, num_imp, cat_imp, ord_enc, col_transformer):
    """Preprocessing konsisten untuk training, evaluasi, dan inferensi."""
    df_num = pd.DataFrame(
        num_imp.transform(df_raw[NUMERIC_COLS]),
        columns=NUMERIC_COLS,
        index=df_raw.index,
    )
    df_cat = pd.DataFrame(
        cat_imp.transform(df_raw[CATEGORICAL_COLS]),
        columns=CATEGORICAL_COLS,
        index=df_raw.index,
    )
    df_cat_code = pd.DataFrame(
        ord_enc.transform(df_cat),
        columns=CATEGORICAL_COLS,
        index=df_raw.index,
    )
    combined = pd.concat([df_num, df_cat_code], axis=1)
    return col_transformer.transform(combined)


def _compute_global_shap_summary(shap_matrix, X_sample, feature_names):
    """Menghitung ringkasan Global SHAP termasuk kekuatan (|SHAP|) dan arah (+ / -)."""
    rows = []
    for idx, feat in enumerate(feature_names):
        sv = shap_matrix[:, idx]
        fv = X_sample[:, idx]
        mean_abs = float(np.abs(sv).mean())
        pos_vals = sv[sv > 0]
        neg_vals = sv[sv < 0]
        mean_pos = float(pos_vals.mean()) if pos_vals.size > 0 else 0.0
        mean_neg = float(neg_vals.mean()) if neg_vals.size > 0 else 0.0

        if np.std(fv) > 1e-9 and np.std(sv) > 1e-9:
            corr = float(np.corrcoef(fv, sv)[0, 1])
        else:
            corr = 0.0

        if corr > 0.08:
            arah = "Nilai tinggi menaikkan risiko (+)"
        elif corr < -0.08:
            arah = "Nilai tinggi menurunkan risiko (-)"
        else:
            arah = "Pengaruh bervariasi (+/-)"

        rows.append(
            {
                "Fitur": feat,
                "Mean_abs_SHAP": mean_abs,
                "Mean_Pos_SHAP": mean_pos,
                "Mean_Neg_SHAP": mean_neg,
                "Korelasi_Arah": corr,
                "Arah_Pengaruh": arah,
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("Mean_abs_SHAP", ascending=False)
        .reset_index(drop=True)
    )


def train_and_save(data_path=DATA_PATH, bundle_path=BUNDLE_PATH):
    df = pd.read_csv(data_path)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="raise").astype(int)

    X = df[NUMERIC_COLS + CATEGORICAL_COLS].copy()
    y = df[TARGET].copy()

    # Split stratifikasi 80:20 (setara gabungan train+valid 3.152 vs test final 789 di penelitian)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    # 1. Fit imputer & ordinal encoder hanya pada data train
    num_imp = SimpleImputer(strategy="median")
    tr_num = pd.DataFrame(
        num_imp.fit_transform(X_train[NUMERIC_COLS]),
        columns=NUMERIC_COLS,
        index=X_train.index,
    )

    cat_imp = SimpleImputer(strategy="most_frequent")
    tr_cat = pd.DataFrame(
        cat_imp.fit_transform(X_train[CATEGORICAL_COLS]),
        columns=CATEGORICAL_COLS,
        index=X_train.index,
    )

    ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    tr_cat_code = pd.DataFrame(
        ord_enc.fit_transform(tr_cat),
        columns=CATEGORICAL_COLS,
        index=X_train.index,
    )

    tr_code = pd.concat([tr_num, tr_cat_code], axis=1)

    # 2. Penanganan imbalance dengan SMOTENC hanya pada data train
    cat_indices = [tr_code.columns.get_loc(c) for c in CATEGORICAL_COLS]
    minority_count = int(y_train.value_counts().min())
    sampler = SMOTENC(
        categorical_features=cat_indices,
        random_state=SEED,
        k_neighbors=min(5, minority_count - 1),
    )
    X_resampled, y_resampled = sampler.fit_resample(tr_code, y_train)
    X_resampled = pd.DataFrame(X_resampled, columns=tr_code.columns)
    y_resampled = np.asarray(y_resampled)

    # 3. ColumnTransformer: Numerik + MaritalStatus (1 kolom) + OHE PreferedOrderCat
    col_transformer = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_COLS),
            ("label", "passthrough", LABEL_COLS),
            ("cat", make_ohe(), OHE_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    X_train_final = col_transformer.fit_transform(X_resampled)
    X_test_final = transform_features(X_test, num_imp, cat_imp, ord_enc, col_transformer)

    # Buat nama fitur yang mudah dibaca manusia (aman untuk format float maupun int)
    raw_names = col_transformer.get_feature_names_out()
    pref_cats = ord_enc.categories_[CATEGORICAL_COLS.index("PreferedOrderCat")]
    rename_map = {}
    for i, cat in enumerate(pref_cats):
        rename_map[f"PreferedOrderCat_{float(i)}"] = f"PreferedOrderCat_{cat}"
        rename_map[f"PreferedOrderCat_{int(i)}"] = f"PreferedOrderCat_{cat}"
    feature_names = [rename_map.get(str(n), str(n)) for n in raw_names]

    # 4. Latih model terbaik (Random Forest + SMOTENC)
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(X_train_final, y_resampled)

    # 5. Evaluasi pada held-out test set (default threshold = 0.50)
    y_pred = model.predict(X_test_final)
    y_prob = model.predict_proba(X_test_final)[:, 1]
    y_test_arr = np.asarray(y_test, dtype=int)

    metrics = {
        "Accuracy": float(accuracy_score(y_test_arr, y_pred)),
        "Precision": float(precision_score(y_test_arr, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_test_arr, y_pred, zero_division=0)),
        "F1": float(f1_score(y_test_arr, y_pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_test_arr, y_prob)),
        "PR_AUC": float(average_precision_score(y_test_arr, y_prob)),
    }
    cm = confusion_matrix(y_test_arr, y_pred).tolist()
    fpr, tpr, _ = roc_curve(y_test_arr, y_prob)
    pr_prec, pr_rec, _ = precision_recall_curve(y_test_arr, y_prob)

    # 6. Hitung Global SHAP (sample hingga 250 baris test untuk Beeswarm & analisis arah +/-)
    explainer = shap.TreeExplainer(model)
    expected_value = extract_class1_expected_value(explainer.expected_value)
    n_sample = min(250, X_test_final.shape[0])
    X_shap_sample = np.asarray(X_test_final[:n_sample], dtype=np.float32)
    shap_vals_global = extract_class1_shap(explainer.shap_values(X_shap_sample)).astype(np.float32)
    global_shap_df = _compute_global_shap_summary(shap_vals_global, X_shap_sample, feature_names)

    # Ringkasan kualitas dataset & default UI
    missing_summary = df[NUMERIC_COLS + CATEGORICAL_COLS].isna().sum()
    missing_dict = {k: int(v) for k, v in missing_summary.items() if v > 0}
    dataset_summary = {
        "total_rows": int(len(df)),
        "churn_count": int((df[TARGET] == 1).sum()),
        "non_churn_count": int((df[TARGET] == 0).sum()),
        "churn_rate": float(df[TARGET].mean()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_counts": missing_dict,
        "train_dev_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    ui_defaults = {
        "marital_options": sorted(df["MaritalStatus"].dropna().unique().tolist()),
        "order_cat_options": sorted(df["PreferedOrderCat"].dropna().unique().tolist()),
        "numeric_stats": {
            col: {
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "median": float(df[col].median()),
            }
            for col in NUMERIC_COLS
        },
    }

    bundle = {
        "bundle_version": BUNDLE_VERSION,
        "model": model,
        "num_imp": num_imp,
        "cat_imp": cat_imp,
        "ord_enc": ord_enc,
        "col_transformer": col_transformer,
        "feature_names": feature_names,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "metrics": metrics,
        "confusion_matrix": cm,
        "y_test": y_test_arr.astype(np.int8),
        "y_prob_test": y_prob.astype(np.float32),
        "roc_curve": {"fpr": fpr.astype(np.float32), "tpr": tpr.astype(np.float32)},
        "pr_curve": {"precision": pr_prec.astype(np.float32), "recall": pr_rec.astype(np.float32)},
        "expected_value": expected_value,
        "global_shap": global_shap_df,
        "global_shap_values": shap_vals_global,
        "global_shap_X": X_shap_sample,
        "benchmark_results": pd.DataFrame(EXPERIMENT_BENCHMARK),
        "dataset_summary": dataset_summary,
        "ui_defaults": ui_defaults,
        "model_name": "Random Forest + SMOTENC",
    }

    os.makedirs(os.path.dirname(bundle_path), exist_ok=True)
    joblib.dump(bundle, bundle_path, compress=3)
    print(f"Model berhasil disimpan ke: {bundle_path}")
    print("Metrik Test Set:", {k: round(v, 4) for k, v in metrics.items()})
    return bundle


if __name__ == "__main__":
    train_and_save()