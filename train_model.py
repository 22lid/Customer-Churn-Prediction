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
)
from imblearn.over_sampling import SMOTENC

warnings.filterwarnings("ignore")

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


def make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def extract_class1_shap(shap_vals):
    """Menyamakan format output SHAP lintas versi (list vs 3D array)."""
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1])
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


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


def train_and_save(data_path=DATA_PATH, bundle_path=BUNDLE_PATH):
    df = pd.read_csv(data_path)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="raise").astype(int)

    X = df[NUMERIC_COLS + CATEGORICAL_COLS].copy()
    y = df[TARGET].copy()

    # Split stratifikasi 80:20 (setara train+valid vs test final di notebook)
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

    # Buat nama fitur yang mudah dibaca manusia
    raw_names = col_transformer.get_feature_names_out()
    pref_cats = ord_enc.categories_[CATEGORICAL_COLS.index("PreferedOrderCat")]
    rename_map = {f"PreferedOrderCat_{float(i)}": f"PreferedOrderCat_{cat}" for i, cat in enumerate(pref_cats)}
    feature_names = [rename_map.get(str(n), str(n)) for n in raw_names]

    # 4. Latih model terbaik (Random Forest)
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(X_train_final, y_resampled)

    # 5. Evaluasi pada test set asli
    y_pred = model.predict(X_test_final)
    y_prob = model.predict_proba(X_test_final)[:, 1]

    metrics = {
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "F1": float(f1_score(y_test, y_pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_test, y_prob)),
        "PR_AUC": float(average_precision_score(y_test, y_prob)),
    }
    cm = confusion_matrix(y_test, y_pred).tolist()

    # 6. Hitung Global SHAP (sample 200 baris test agar cepat)
    explainer = shap.TreeExplainer(model)
    n_sample = min(200, X_test_final.shape[0])
    shap_vals_global = extract_class1_shap(explainer.shap_values(X_test_final[:n_sample]))
    global_shap_df = pd.DataFrame(
        {
            "Fitur": feature_names,
            "Mean_abs_SHAP": np.abs(shap_vals_global).mean(axis=0),
        }
    ).sort_values("Mean_abs_SHAP", ascending=False).reset_index(drop=True)

    # Simpan ringkasan pilihan & rentang fitur untuk UI dashboard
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
        "global_shap": global_shap_df,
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