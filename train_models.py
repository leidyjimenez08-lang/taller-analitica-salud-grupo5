import os
import json
import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

load_dotenv()

DEFAULT_DB_URL = (
    "postgresql://estudiante:Salud2026*@"
    "ep-patient-dream-bcbryqye-pooler.c-16.us-east-1.aws.neon.tech/neondb?sslmode=require"
)


def get_engine():
    """Create SQLAlchemy engine configured for psycopg2."""
    db_url = os.getenv("DATABASE_URL_ESTUDIANTE", DEFAULT_DB_URL)
    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql+psycopg2://", 1)
    elif db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return create_engine(db_url)


# Consulta SQL específica del Grupo 5:
# Cruzar citas, pacientes, especialidades (via medicos) e historiales_clinicos
QUERY_GRUPO5 = """
SELECT
    c.id_cita,
    c.fecha_hora,
    c.dias_anticipacion,
    c.es_telemedicina,
    p.fecha_nacimiento,
    p.estrato,
    p.imc,
    p.hipertension,
    p.diabetes,
    e.nombre AS especialidad,
    e.tarifa_base,
    h.nivel_riesgo
FROM citas c
JOIN pacientes p ON c.id_paciente = p.id_paciente
JOIN medicos m ON c.id_medico = m.id_medico
JOIN especialidades e ON m.id_especialidad = e.id_especialidad
LEFT JOIN historiales_clinicos h ON c.id_cita = h.id_cita
"""

NUMERIC_FEATURES = [
    "edad",
    "estrato",
    "imc",
    "hipertension",
    "diabetes",
    "tarifa_base",
    "dias_anticipacion",
]
CATEGORICAL_FEATURES = ["nivel_riesgo"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def limpiar_datos_grupo5(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean dates, numeric outliers, and categorical fields without target leakage."""
    df = df_raw.copy()

    df["fecha_nacimiento"] = pd.to_datetime(df["fecha_nacimiento"], errors="coerce")
    df["fecha_hora"] = pd.to_datetime(df["fecha_hora"], errors="coerce")

    ref_fecha = df["fecha_hora"].where(
        df["fecha_hora"].dt.year >= 2020, pd.Timestamp("2026-06-01")
    )
    df["edad"] = ((ref_fecha - df["fecha_nacimiento"]).dt.days / 365.25).round(1)

    # Filter biologically invalid ages (<0 or >110)
    df = df[(df["edad"] >= 0) & (df["edad"] <= 110)].copy()

    # Replace out-of-range IMC (<12 or >60) with NaN so SimpleImputer fits on train only
    df.loc[(df["imc"] < 12) | (df["imc"] > 60), "imc"] = np.nan

    # Cast boolean columns to int (0/1)
    df["hipertension"] = df["hipertension"].astype(int)
    df["diabetes"] = df["diabetes"].astype(int)
    df["es_telemedicina"] = df["es_telemedicina"].astype(int)

    # Standardize nivel_riesgo whitespace using object dtype (np.nan for missing)
    df["nivel_riesgo"] = (
        df["nivel_riesgo"]
        .apply(lambda x: x.strip() if isinstance(x, str) else np.nan)
        .astype(object)
    )
    df.loc[~df["nivel_riesgo"].isin(["Bajo", "Medio", "Alto"]), "nivel_riesgo"] = np.nan

    return df


def build_preprocessor() -> ColumnTransformer:
    """Create leak-free preprocessing pipeline for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    categories=[["Bajo", "Medio", "Alto"]],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def train_and_evaluate(base_dir: str = "."):
    """Train GaussianNB, MLPClassifier, and AdaBoostClassifier for Grupo 5 and export .joblib."""
    engine = get_engine()
    df_raw = pd.read_sql(QUERY_GRUPO5, con=engine)
    print(f"Registros extraídos (Grupo 5): {df_raw.shape}")

    df_clean = limpiar_datos_grupo5(df_raw)
    print(f"Registros tras limpieza básica: {df_clean.shape}")
    print("Distribución target es_telemedicina (0=Presencial, 1=Telemedicina):")
    print(df_clean["es_telemedicina"].value_counts(normalize=True).round(4))

    X = df_clean[FEATURE_COLUMNS]
    y = df_clean["es_telemedicina"]

    # Split BEFORE fitting preprocessor to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    models = {
        "GaussianNB": (
            GaussianNB(),
            "modelo_gaussian_nb.joblib",
        ),
        "MLPClassifier": (
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=600,
                early_stopping=True,
                random_state=42,
            ),
            "modelo_mlp.joblib",
        ),
        "AdaBoostClassifier": (
            AdaBoostClassifier(
                n_estimators=150,
                learning_rate=0.5,
                random_state=42,
            ),
            "modelo_adaboost.joblib",
        ),
    }

    metrics_list = []
    os.makedirs(base_dir, exist_ok=True)
    joblib.dump(preprocessor, os.path.join(base_dir, "preprocesador_grupo5.joblib"))

    for name, (clf, filename) in models.items():
        clf.fit(X_train_proc, y_train)
        y_pred = clf.predict(X_test_proc)
        y_prob = clf.predict_proba(X_test_proc)[:, 1]

        row = {
            "Modelo": name,
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "F1_Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            "Archivo": filename,
        }
        metrics_list.append(row)
        joblib.dump(clf, os.path.join(base_dir, filename))

        print(f"\n=== {name} ===")
        print(classification_report(y_test, y_pred, zero_division=0))

    metrics_df = pd.DataFrame(metrics_list).sort_values("F1_Score", ascending=False)
    print("\n=== TABLA COMPARATIVA DE MÉTRICAS (GRUPO 5) ===")
    print(metrics_df.to_string(index=False))

    with open(os.path.join(base_dir, "metricas_grupo5.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_list, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    train_and_evaluate(script_dir)
