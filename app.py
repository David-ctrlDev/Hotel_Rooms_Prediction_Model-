# ============================================================
# Despliegue - Predicción de precio promedio de hotel (Medellín)
# ============================================================

import pickle
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------
# 1. Cargar el modelo
# ------------------------------------------------------------
filename = './modelo-final.pkl'
modelo, min_max_scaler, variables = pickle.load(open(filename, 'rb'))

# ------------------------------------------------------------
# 2. Interfaz gráfica
# ------------------------------------------------------------
st.title('🏨 Predicción de precio de habitación en Medellín')
st.markdown('Ingresa las características del hotel para estimar el precio promedio por noche.')

tab1, tab2, tab3, tab4 = st.tabs(['🏨 Hotel', '⭐ Reseñas', '🛎️ Facilidades', '📍 Distancias'])

# --- Tab 1: Datos generales del hotel ---
with tab1:
    avg_availableRooms = st.slider('Habitaciones disponibles', min_value=1, max_value=10, value=4, step=1)
    sizeSqm            = st.slider('Tamaño de habitación (m²)', min_value=15, max_value=159, value=28, step=1)
    maxCapacity        = st.slider('Capacidad máxima (personas)', min_value=1, max_value=8, value=2, step=1)

# --- Tab 2: Puntajes de reseñas ---
with tab2:
    reviewScore                  = st.slider('Puntaje general',              min_value=6.3,  max_value=10.0, value=8.3,  step=0.1)
    reviewCount                  = st.slider('Número de reseñas',             min_value=2,    max_value=2677, value=610,  step=1)
    cat_confort_es               = st.slider('Confort',                       min_value=6.5,  max_value=10.0, value=8.5,  step=0.1)
    cat_instalaciones            = st.slider('Instalaciones',                 min_value=6.3,  max_value=10.0, value=8.3,  step=0.1)
    cat_limpieza                 = st.slider('Limpieza',                      min_value=6.6,  max_value=10.0, value=8.6,  step=0.1)
    cat_personal                 = st.slider('Personal',                      min_value=7.1,  max_value=10.0, value=8.7,  step=0.1)
    cat_relacion_calidad_precio  = st.slider('Relación calidad/precio',       min_value=7.0,  max_value=10.0, value=8.4,  step=0.1)
    cat_ubicacion                = st.slider('Ubicación',                     min_value=6.0,  max_value=10.0, value=8.5,  step=0.1)
    cat_wifi_gratis              = st.slider('WiFi gratis (valoración)',       min_value=6.0,  max_value=10.0, value=8.0,  step=0.1)

# --- Tab 3: Facilidades ---
with tab3:
    fac_traslado  = st.selectbox('Traslado aeropuerto (pago)', ['No', 'Sí'])
    fac_recepcion = st.selectbox('Recepción 24h',              ['No', 'Sí'])
    fac_rest      = st.selectbox('Restaurante',                ['No', 'Sí'])
    fac_aire      = st.selectbox('Aire acondicionado',         ['No', 'Sí'])

    fac_traslado_aeropuerto_pago = 1 if fac_traslado  == 'Sí' else 0
    fac_recepcion_24h            = 1 if fac_recepcion == 'Sí' else 0
    fac_restaurante_val          = 1 if fac_rest      == 'Sí' else 0
    fac_aire_acondicionado       = 1 if fac_aire      == 'Sí' else 0

# --- Tab 4: Distancias a puntos de referencia (km) ---
with tab4:
    st.markdown('Distancia en km desde el hotel a cada punto de referencia.')
    sp_aero_jmc                 = st.number_input('Aeropuerto JMC',              min_value=0.001, max_value=50.0, value=10.0, step=0.1)
    sp_aero_olaya_herrera       = st.number_input('Aeropuerto Olaya Herrera',    min_value=0.001, max_value=50.0, value=5.0,  step=0.1)
    sp_parque_poblado           = st.number_input('Parque El Poblado',           min_value=0.001, max_value=10.0, value=1.5,  step=0.1)
    sp_parque_explora           = st.number_input('Parque Explora',              min_value=0.001, max_value=10.0, value=2.0,  step=0.1)
    sp_parque_lleras            = st.number_input('Parque Lleras',               min_value=0.001, max_value=10.0, value=1.5,  step=0.1)
    sp_picocerro_nutibara       = st.number_input('Cerro Nutibara',              min_value=0.001, max_value=10.0, value=2.0,  step=0.1)
    sp_tren_acevedo             = st.number_input('Estación Acevedo (Metro)',     min_value=0.001, max_value=10.0, value=2.0,  step=0.1)
    sp_plaza_cisneros           = st.number_input('Plaza Cisneros',              min_value=0.001, max_value=10.0, value=1.5,  step=0.1)
    sp_segundo_parque_laureles  = st.number_input('2do Parque de Laureles',      min_value=0.001, max_value=10.0, value=2.0,  step=0.1)
    sp_parque_cisneros          = st.number_input('Parque Cisneros',             min_value=0.001, max_value=10.0, value=1.5,  step=0.1)
    sp_parque_pies_descalzos    = st.number_input('Parque Pies Descalzos',       min_value=0.001, max_value=10.0, value=1.5,  step=0.1)
    sp_puerta_urbana            = st.number_input('Puerta Urbana',               min_value=0.001, max_value=10.0, value=1.5,  step=0.1)
    sp_monumento_raza           = st.number_input('Monumento a la Raza',         min_value=0.001, max_value=10.0, value=1.5,  step=0.1)
    sp_parque_47d_71            = st.number_input('Parque Calle 47 / Cra 71',    min_value=0.1,   max_value=5.0,  value=1.0,  step=0.1)
    sp_parque_pinocho           = st.number_input('Parque Pinocho',              min_value=0.4,   max_value=5.0,  value=1.3,  step=0.1)
    sp_metroestadio             = st.number_input('Metroestadio',                min_value=0.15,  max_value=10.0, value=1.1,  step=0.1)
    sp_parque_fresa             = st.number_input('Parque La Fresa',             min_value=0.15,  max_value=5.0,  value=0.9,  step=0.1)
    sp_parque_lineal_presidenta = st.number_input('Parque Lineal La Presidenta', min_value=0.2,   max_value=5.0,  value=1.1,  step=0.1)
    sp_parque_triangulo         = st.number_input('Parque El Triángulo',         min_value=0.3,   max_value=5.0,  value=1.3,  step=0.1)
    sp_parque_mangos            = st.number_input('Parque Los Mangos',           min_value=0.001, max_value=5.0,  value=1.0,  step=0.1)
    sp_parque_belen             = st.number_input('Parque Belén',                min_value=0.85,  max_value=5.0,  value=2.2,  step=0.1)
    sp_museo_antioquia          = st.number_input('Museo de Antioquia',          min_value=2.1,   max_value=5.0,  value=3.2,  step=0.1)

# ------------------------------------------------------------
# 3. Predicción
# ------------------------------------------------------------
if st.button('💰 Predecir precio'):

    datos_crudos = {
        'avg_availableRooms':           avg_availableRooms,
        'sizeSqm':                      sizeSqm,
        'maxCapacity':                  maxCapacity,
        'reviewScore':                  reviewScore,
        'reviewCount':                  reviewCount,
        'cat_confort_es':               cat_confort_es,
        'cat_instalaciones':            cat_instalaciones,
        'cat_limpieza':                 cat_limpieza,
        'cat_personal':                 cat_personal,
        'cat_relacion_calidad_precio':  cat_relacion_calidad_precio,
        'cat_ubicacion':                cat_ubicacion,
        'cat_wifi_gratis':              cat_wifi_gratis,
        'fac_traslado_aeropuerto_pago': fac_traslado_aeropuerto_pago,
        'fac_recepcion_24h':            fac_recepcion_24h,
        'fac_restaurante':              fac_restaurante_val,
        'fac_aire_acondicionado':       fac_aire_acondicionado,
        'sp_aero_jmc':                  sp_aero_jmc,
        'sp_aero_olaya_herrera':        sp_aero_olaya_herrera,
        'sp_parque_poblado':            sp_parque_poblado,
        'sp_parque_explora':            sp_parque_explora,
        'sp_parque_lleras':             sp_parque_lleras,
        'sp_picocerro_nutibara':        sp_picocerro_nutibara,
        'sp_tren_acevedo':              sp_tren_acevedo,
        'sp_plaza_cisneros':            sp_plaza_cisneros,
        'sp_segundo_parque_laureles':   sp_segundo_parque_laureles,
        'sp_parque_cisneros':           sp_parque_cisneros,
        'sp_parque_pies_descalzos':     sp_parque_pies_descalzos,
        'sp_puerta_urbana':             sp_puerta_urbana,
        'sp_monumento_raza':            sp_monumento_raza,
        'sp_parque_47d_71':             sp_parque_47d_71,
        'sp_parque_pinocho':            sp_parque_pinocho,
        'sp_metroestadio':              sp_metroestadio,
        'sp_parque_fresa':              sp_parque_fresa,
        'sp_parque_lineal_presidenta':  sp_parque_lineal_presidenta,
        'sp_parque_triangulo':          sp_parque_triangulo,
        'sp_parque_mangos':             sp_parque_mangos,
        'sp_parque_belen':              sp_parque_belen,
        'sp_museo_antioquia':           sp_museo_antioquia,
    }

    data = pd.DataFrame([datos_crudos])

    # Convertir fac_ a category (igual que en entrenamiento)
    for col in ['fac_traslado_aeropuerto_pago', 'fac_recepcion_24h',
                'fac_restaurante', 'fac_aire_acondicionado']:
        data[col] = data[col].astype('category')

    # get_dummies con drop_first=True (igual que en entrenamiento)
    data_preparada = pd.get_dummies(
        data,
        columns=['fac_traslado_aeropuerto_pago', 'fac_recepcion_24h',
                 'fac_restaurante', 'fac_aire_acondicionado'],
        drop_first=True,
        dtype=int
    )

    # Alinear columnas con las del modelo
    data_preparada = data_preparada.reindex(columns=variables, fill_value=0)

    # Normalizar (solo transform, nunca fit en despliegue)
    variables_numericas = data_preparada.select_dtypes(include=['float64', 'int64']).columns
    data_preparada[variables_numericas] = min_max_scaler.transform(data_preparada[variables_numericas])

    # Predicción
    Y_pred = modelo.predict(data_preparada)
    precio = Y_pred[0]

    st.success(f'💰 Precio estimado por noche: **${precio:,.0f} COP**')
    st.info(f'Rango aproximado (±10%): ${precio * 0.9:,.0f} – ${precio * 1.1:,.0f} COP')
