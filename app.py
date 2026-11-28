import json
import os
import joblib
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Grupo 5 · Recomendador Telemedicina vs. Presencial",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 Grupo 5: Recomendador de Modalidad (Telemedicina vs. Presencial)")
st.caption(
    "Asistente de agendamiento para descongestionar consultorios físicos migrando a telemedicina "
    "consultas aptas sin comprometer la seguridad clínica."
)

st.sidebar.header("Navegación · Grupo 5")
opcion = st.sidebar.radio(
    "Selecciona un Módulo:",
    [
        "1. Asistente de Agendamiento (3 Modelos)",
        "2. Comparativa de Modelos ML",
        "3. Monitor de Citas en Vivo (Neon)",
    ],
)

DATABASE_URL_ESTUDIANTE = os.getenv(
    "DATABASE_URL_ESTUDIANTE",
    "postgresql://estudiante:Salud2026*@"
    "ep-patient-dream-bcbryqye-pooler.c-16.us-east-1.aws.neon.tech/neondb?sslmode=require",
)


@st.cache_resource
def get_engine():
    """Create and cache SQLAlchemy engine for Neon PostgreSQL."""
    if not DATABASE_URL_ESTUDIANTE:
        return None
    url = DATABASE_URL_ESTUDIANTE
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg2://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return create_engine(url)


@st.cache_resource
def load_artifact(filename: str):
    """Load a .joblib artifact from the project directory."""
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        return None
    return joblib.load(path)


@st.cache_data(ttl=300)
def fetch_specialties():
    """Fetch specialties and base fees from Neon PostgreSQL."""
    engine = get_engine()
    if engine is None:
        return pd.DataFrame()
    with engine.connect() as conn:
        df = pd.read_sql(
            text("SELECT nombre, tarifa_base FROM especialidades ORDER BY nombre;"),
            conn,
        )
    esp_map = {
        "ginecologia": "Ginecología",
        "pediatría": "Pediatría",
        "ortopedia y traumatología": "Ortopedia y Traumatología",
        "nutrición y dietética": "Nutrición y Dietética",
    }
    df["nombre"] = (
        df["nombre"]
        .astype(str)
        .str.strip()
        .apply(lambda x: esp_map.get(x.lower(), x))
    )
    return df.drop_duplicates(subset=["nombre"]).sort_values("nombre")


@st.cache_data(ttl=120)
def fetch_live_appointments():
    """Fetch live appointments joined with patients, specialties, and clinical history."""
    engine = get_engine()
    if engine is None:
        return None
    query = """
    SELECT
        c.id_cita,
        c.fecha_hora,
        c.dias_anticipacion,
        c.es_telemedicina,
        c.estado AS estado_cita,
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
    ORDER BY c.id_cita DESC
    LIMIT 1000;
    """
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)
    df["modalidad"] = df["es_telemedicina"].map(
        {True: "Telemedicina", False: "Presencial"}
    )
    df["nivel_riesgo"] = df["nivel_riesgo"].fillna("Sin registro")
    return df


if opcion == "1. Asistente de Agendamiento (3 Modelos)":
    st.subheader("🩺 Evaluación de Perfil del Paciente y Recomendación de Modalidad")

    preproc = load_artifact("preprocesador_grupo5.joblib")
    m_gnb = load_artifact("modelo_gaussian_nb.joblib")
    m_mlp = load_artifact("modelo_mlp.joblib")
    m_ada = load_artifact("modelo_adaboost.joblib")

    tarifa_default = 85000.0
    try:
        df_esp = fetch_specialties()
    except Exception:
        df_esp = pd.DataFrame()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Perfil Demográfico y Agenda**")
        edad = st.number_input("Edad (años):", min_value=0, max_value=110, value=38)
        estrato = st.selectbox("Estrato socioeconómico:", [1, 2, 3, 4, 5, 6], index=2)
        dias_anticipacion = st.slider(
            "Días de anticipación de la cita:", min_value=1, max_value=60, value=14
        )

    with col2:
        st.markdown("**Perfil Clínico**")
        imc = st.number_input(
            "Índice de Masa Corporal (IMC):",
            min_value=12.0,
            max_value=60.0,
            value=24.8,
            step=0.1,
        )
        nivel_riesgo = st.selectbox(
            "Nivel de riesgo clínico:", ["Bajo", "Medio", "Alto"], index=0
        )
        hipertension = st.checkbox("Antecedente de Hipertensión")
        diabetes = st.checkbox("Antecedente de Diabetes")

    with col3:
        st.markdown("**Especialidad y Tarifa**")
        if not df_esp.empty:
            sel_esp = st.selectbox(
                "Especialidad:",
                ["Personalizada"] + df_esp["nombre"].tolist(),
            )
            if sel_esp != "Personalizada":
                tarifa_default = float(
                    df_esp.loc[df_esp["nombre"] == sel_esp, "tarifa_base"].iloc[0]
                )
        tarifa_base = st.number_input(
            "Tarifa base ($ COP):",
            min_value=30000.0,
            max_value=300000.0,
            value=tarifa_default,
            step=5000.0,
        )

    if st.button("Evaluar Modalidad Óptima", type="primary"):
        if any(x is None for x in (preproc, m_gnb, m_mlp, m_ada)):
            st.error(
                "Faltan archivos `.joblib` del Grupo 5. Ejecuta `train_models.py` primero."
            )
        else:
            X_raw = pd.DataFrame(
                [
                    {
                        "edad": float(edad),
                        "estrato": int(estrato),
                        "imc": float(imc),
                        "hipertension": int(hipertension),
                        "diabetes": int(diabetes),
                        "tarifa_base": float(tarifa_base),
                        "dias_anticipacion": int(dias_anticipacion),
                        "nivel_riesgo": nivel_riesgo,
                    }
                ]
            )
            X_proc = preproc.transform(X_raw)

            modelos_dict = {
                "GaussianNB": m_gnb,
                "MLPClassifier": m_mlp,
                "AdaBoostClassifier": m_ada,
            }

            resultados = []
            votos_tele = 0
            probs_tele = []
            for nombre, clf in modelos_dict.items():
                pred = int(clf.predict(X_proc)[0])
                prob_tele = float(clf.predict_proba(X_proc)[0][1])
                probs_tele.append(prob_tele)
                votos_tele += pred
                resultados.append(
                    {
                        "Modelo": nombre,
                        "Predicción": "Telemedicina" if pred == 1 else "Presencial",
                        "Prob. Telemedicina (%)": round(prob_tele * 100, 1),
                        "Prob. Presencial (%)": round((1 - prob_tele) * 100, 1),
                    }
                )

            prob_media = sum(probs_tele) / len(probs_tele)
            consenso_tele = votos_tele >= 2

            st.divider()
            kpi1, kpi2, kpi3 = st.columns(3)
            kpi1.metric(
                "Consenso ML (3 modelos)",
                "Telemedicina" if consenso_tele else "Presencial",
            )
            kpi2.metric("Votos a Telemedicina", f"{votos_tele} de 3")
            kpi3.metric("Probabilidad Promedio Telemedicina", f"{prob_media * 100:.1f}%")

            st.markdown("### Regla de Decisión Clínica y Operativa")
            bandera_roja = (
                nivel_riesgo == "Alto"
                or (hipertension and diabetes and imc >= 35.0)
            )

            if bandera_roja:
                st.error(
                    "**Decisión Final: ATENCIÓN PRESENCIAL OBLIGATORIA.**\n\n"
                    "Aunque se busque descongestionar consultorios, el perfil clínico presenta "
                    "riesgo elevado (`nivel_riesgo = Alto` o comorbilidad metabólica severa). "
                    "No se debe migrar a telemedicina para no comprometer la seguridad clínica."
                )
            elif consenso_tele:
                st.success(
                    "**Decisión Final: RECOMENDAR TELEMEDICINA.**\n\n"
                    "El perfil del paciente es clínicamente apto (sin banderas rojas de alto riesgo) "
                    "y el consenso de los modelos favorece atención virtual. Migrar esta cita ayuda a "
                    "descongestionar consultorios físicos y optimizar la agenda."
                )
            else:
                st.info(
                    "**Decisión Final: MANTENER MODALIDAD PRESENCIAL.**\n\n"
                    "Los modelos sugieren mayor idoneidad de consulta presencial para este perfil "
                    "socioeconómico y clínico. Asignar consultorio físico estándar."
                )

            res_df = pd.DataFrame(resultados)
            st.markdown("### Detalle por Modelo (.joblib)")
            st.dataframe(res_df, width="stretch", hide_index=True)
            st.bar_chart(
                res_df.set_index("Modelo")[
                    ["Prob. Telemedicina (%)", "Prob. Presencial (%)"]
                ]
            )

elif opcion == "2. Comparativa de Modelos ML":
    st.subheader("📊 Comparativa de Desempeño: GaussianNB vs. MLPClassifier vs. AdaBoostClassifier")
    metrics_path = os.path.join(BASE_DIR, "metricas_grupo5.json")
    if not os.path.exists(metrics_path):
        st.warning("Aún no existe `metricas_grupo5.json`. Ejecuta `train_models.py` primero.")
    else:
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)
        df_metrics = pd.DataFrame(metrics_data).sort_values("F1_Score", ascending=False)
        st.dataframe(df_metrics, width="stretch", hide_index=True)

        st.markdown("**Comparación visual de métricas en conjunto de prueba (20%)**")
        chart_df = df_metrics.set_index("Modelo")[
            ["Accuracy", "F1_Score", "Precision", "Recall", "ROC_AUC"]
        ]
        st.bar_chart(chart_df)

        mejor = df_metrics.iloc[0]
        st.info(
            f"Mejor equilibrio F1 en prueba: **{mejor['Modelo']}** "
            f"(F1 = {mejor['F1_Score']:.4f}, Accuracy = {mejor['Accuracy']:.4f}, "
            f"ROC-AUC = {mejor['ROC_AUC']:.4f})."
        )

elif opcion == "3. Monitor de Citas en Vivo (Neon)":
    st.subheader("📡 Monitor Operativo de Modalidad en Base de Datos (Neon)")
    try:
        df_live = fetch_live_appointments()
    except Exception as exc:
        df_live = None
        st.error(f"Error al consultar Neon PostgreSQL: {exc}")

    if df_live is not None and not df_live.empty:
        total = len(df_live)
        n_tele = int(df_live["es_telemedicina"].sum())
        n_pres = total - n_tele
        pct_tele = (n_tele / total) * 100

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Citas", f"{total:,}")
        c2.metric("Presencial", f"{n_pres:,}")
        c3.metric("Telemedicina", f"{n_tele:,}")
        c4.metric("% Telemedicina Actual", f"{pct_tele:.1f}%")

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Distribución por Modalidad**")
            st.bar_chart(df_live["modalidad"].value_counts())
        with g2:
            st.markdown("**Modalidad según Nivel de Riesgo**")
            tabla_riesgo = pd.crosstab(df_live["nivel_riesgo"], df_live["modalidad"])
            st.bar_chart(tabla_riesgo)

        st.dataframe(df_live, width="stretch", hide_index=True)
    elif df_live is not None:
        st.warning("No se encontraron citas en la base de datos.")
