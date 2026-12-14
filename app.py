import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Random Forest - IA UniPacífico", layout="wide")

@st.cache_resource
def cargar_modelos():
    mod_ind = joblib.load("modelo_industrial.joblib")
    mod_bank = joblib.load("modelo_bank.joblib")
    return mod_ind, mod_bank

modelo_industrial, modelo_bank = cargar_modelos()

st.title("Predicción con Random Forest (Aprendizaje Supervisado)")
st.caption("Universidad del Pacífico · Ingeniería de Sistemas · Inteligencia Artificial")

tab1, tab2 = st.tabs(["Caso 1: Mantenimiento Industrial", "Caso 2: Bank Marketing"])

# ==================== PESTAÑA 1: CASO INDUSTRIAL ====================
with tab1:
    st.subheader("Predicción de Falla Crítica en Maquinaria (Próximas 48h)")
    col1, col2, col3 = st.columns(3)

    with col1:
        tipo_equipo = st.selectbox("Tipo de equipo", [
            "Grúa Pórtico", "Montacargas Pesado", "Cinta Transportadora", "Compresor Industrial"
        ])
        turno_operacion = st.selectbox("Turno de operación", ["Mañana", "Tarde", "Noche"])
        plan_mantenimiento = st.selectbox("Plan de mantenimiento", ["Preventivo", "Correctivo", "Predictivo"])
        antiguedad_anios = st.slider("Antigüedad (años)", 1, 15, 6)

    with col2:
        temperatura_motor = st.slider("Temperatura del motor (°C)", 45.0, 130.0, 85.0)
        vibracion_mm_s = st.slider("Vibración (mm/s)", 0.5, 18.0, 4.5)
        velocidad_rpm = st.slider("Velocidad (RPM)", 600.0, 2600.0, 1550.0)

    with col3:
        presion_aceite_bar = st.slider("Presión de aceite (bar)", 1.2, 8.5, 4.8)
        horas_operacion = st.slider("Horas de operación", 100.0, 2500.0, 1200.0)
        carga_porcentaje = st.slider("Carga utilizada (%)", 15.0, 100.0, 72.0)

    if st.button("Evaluar riesgo de falla", type="primary"):
        entrada_ind = pd.DataFrame([{
            "tipo_equipo": tipo_equipo,
            "turno_operacion": turno_operacion,
            "plan_mantenimiento": plan_mantenimiento,
            "temperatura_motor": temperatura_motor,
            "vibracion_mm_s": vibracion_mm_s,
            "velocidad_rpm": velocidad_rpm,
            "presion_aceite_bar": presion_aceite_bar,
            "horas_operacion": horas_operacion,
            "carga_porcentaje": carga_porcentaje,
            "antiguedad_anios": float(antiguedad_anios)
        }])

        prob_falla = modelo_industrial.predict_proba(entrada_ind)[0, 1]
        pred_falla = modelo_industrial.predict(entrada_ind)[0]

        if pred_falla == 1:
            st.error(f" ALERTA: FALLA CRÍTICA ESTIMADA (Probabilidad: {prob_falla:.1%})")
        else:
            st.success(f" OPERACIÓN NORMAL (Probabilidad de falla: {prob_falla:.1%})")

# ==================== PESTAÑA 2: BANK MARKETING ====================
with tab2:
    st.subheader("Predicción de Contratación de Depósito a Plazo")
    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input("Edad", min_value=18, max_value=95, value=35)
        job = st.selectbox("Ocupación", [
            "admin.", "blue-collar", "entrepreneur", "housemaid", "management",
            "retired", "self-employed", "services", "student", "technician", "unemployed", "unknown"
        ])
        marital = st.selectbox("Estado civil", ["married", "single", "divorced"])
        education = st.selectbox("Educación", ["primary", "secondary", "tertiary", "unknown"])
        default = st.selectbox("¿Tiene crédito en mora?", ["no", "yes"])

    with c2:
        balance = st.number_input("Saldo promedio anual (€)", value=1200)
        housing = st.selectbox("¿Crédito hipotecario?", ["yes", "no"])
        loan = st.selectbox("¿Préstamo personal?", ["no", "yes"])
        contact = st.selectbox("Tipo de contacto", ["cellular", "telephone", "unknown"])
        day = st.slider("Día del mes del último contacto", 1, 31, 15)

    with c3:
        month = st.selectbox("Mes del último contacto", [
            "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"
        ])
        campaign = st.number_input("Contactos en esta campaña", min_value=1, max_value=50, value=2)
        pdays = st.number_input("Días desde campaña anterior (-1 = nunca)", min_value=-1, max_value=900, value=-1)
        previous = st.number_input("Contactos previos", min_value=0, max_value=50, value=0)
        poutcome = st.selectbox("Resultado campaña anterior", ["unknown", "failure", "other", "success"])

    if st.button("Predecir contratación", type="primary"):
        entrada_bank = pd.DataFrame([{
            "age": age, "job": job, "marital": marital, "education": education,
            "default": default, "balance": balance, "housing": housing, "loan": loan,
            "contact": contact, "day": day, "month": month, "campaign": campaign,
            "pdays": pdays, "previous": previous, "poutcome": poutcome
        }])

        prob_yes = modelo_bank.predict_proba(entrada_bank)[0, 1]
        pred_yes = modelo_bank.predict(entrada_bank)[0]

        if pred_yes == 1:
            st.success(f" EL CLIENTE CONTRATARÁ EL DEPÓSITO (Probabilidad: {prob_yes:.1%})")
        else:
            st.warning(f" NO CONTRATARÁ EL DEPÓSITO (Probabilidad de contratación: {prob_yes:.1%})")