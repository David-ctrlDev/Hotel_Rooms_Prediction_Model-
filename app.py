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

scaler_min = dict(zip(min_max_scaler.feature_names_in_, min_max_scaler.data_min_))
scaler_max = dict(zip(min_max_scaler.feature_names_in_, min_max_scaler.data_max_))

# ------------------------------------------------------------
# 2. Helper: slider con indicador de posición en el rango
# ------------------------------------------------------------
def slider_con_rango(label, var, step, fmt_int=False, help_text=None):
    vmin = float(scaler_min[var])
    vmax = float(scaler_max[var])
    vmid = vmin + (vmax - vmin) * 0.5
    vmid = round(vmid) if fmt_int else round(vmid, 2)
    val = st.slider(
        label,
        min_value=int(vmin) if fmt_int else vmin,
        max_value=int(vmax) if fmt_int else vmax,
        value=int(vmid) if fmt_int else vmid,
        step=int(step) if fmt_int else step,
        help=help_text
    )
    pct = int((val - vmin) / (vmax - vmin) * 100)
    color = "#2ecc71" if pct >= 60 else "#f39c12" if pct >= 30 else "#e74c3c"
    label_min = str(int(vmin)) if fmt_int else f"{vmin:.2f}"
    label_max = str(int(vmax)) if fmt_int else f"{vmax:.2f}"
    st.markdown(
        f'<p style="font-size:11px;color:gray;margin-top:-12px;margin-bottom:6px;">'
        f'Posición en el rango: <span style="color:{color};font-weight:600">{pct}%</span>'
        f' &nbsp;|&nbsp; mín={label_min} &nbsp; máx={label_max}</p>',
        unsafe_allow_html=True
    )
    return val

# ------------------------------------------------------------
# 3. Interfaz
# ------------------------------------------------------------
st.title('🏨 Predicción de precio de habitación en Medellín')
st.markdown('Ingresa las características del hotel para estimar el precio promedio por noche.')

tab1, tab2, tab3, tab4 = st.tabs(['🏨 Hotel', '⭐ Reseñas', '🛎️ Facilidades', '📍 Distancias'])

with tab1:
    avg_availableRooms = slider_con_rango(
        'Habitaciones disponibles', 'avg_availableRooms', step=1, fmt_int=True)
    sizeSqm = slider_con_rango(
        'Tamaño de habitación (m²)', 'sizeSqm', step=1, fmt_int=True,
        help_text='Variable con mayor impacto: cambia ~$180k COP de mínimo a máximo')
    maxCapacity = slider_con_rango(
        'Capacidad máxima (personas)', 'maxCapacity', step=1, fmt_int=True)

with tab2:
    st.caption('Mover de mínimo a máximo en estas variables mueve el precio entre $60k y $85k COP.')
    reviewScore                 = slider_con_rango('Puntaje general',          'reviewScore',                step=0.1)
    reviewCount                 = slider_con_rango('Número de reseñas',         'reviewCount',                step=10.0, fmt_int=True)
    cat_confort_es              = slider_con_rango('Confort',                   'cat_confort_es',             step=0.1)
    cat_instalaciones           = slider_con_rango('Instalaciones',             'cat_instalaciones',          step=0.1)
    cat_limpieza                = slider_con_rango('Limpieza',                  'cat_limpieza',               step=0.1)
    cat_personal                = slider_con_rango('Personal',                  'cat_personal',               step=0.1)
    cat_relacion_calidad_precio = slider_con_rango('Relación calidad/precio',   'cat_relacion_calidad_precio',step=0.1)
    cat_ubicacion               = slider_con_rango('Ubicación',                 'cat_ubicacion',              step=0.1)
    cat_wifi_gratis             = slider_con_rango('WiFi gratis (valoración)',   'cat_wifi_gratis',            step=0.1)

with tab3:
    st.caption('Presencia o ausencia de cada facilidad.')
    fac_traslado_aeropuerto_pago_1 = 1 if st.selectbox('Traslado aeropuerto (pago)', ['No', 'Sí']) == 'Sí' else 0
    fac_recepcion_24h_1            = 1 if st.selectbox('Recepción 24h',              ['No', 'Sí']) == 'Sí' else 0
    fac_restaurante_1              = 1 if st.selectbox('Restaurante',                ['No', 'Sí']) == 'Sí' else 0
    fac_aire_acondicionado_1       = 1 if st.selectbox('Aire acondicionado',         ['No', 'Sí']) == 'Sí' else 0

with tab4:
    st.caption('Distancia en km desde el hotel a cada punto de referencia. Los rangos corresponden a los valores observados en el dataset.')
    sp_aero_jmc                 = slider_con_rango('Aeropuerto JMC',              'sp_aero_jmc',                step=0.1)
    sp_aero_olaya_herrera       = slider_con_rango('Aeropuerto Olaya Herrera',    'sp_aero_olaya_herrera',      step=0.05)
    sp_parque_poblado           = slider_con_rango('Parque El Poblado',           'sp_parque_poblado',          step=0.1)
    sp_parque_explora           = slider_con_rango('Parque Explora',              'sp_parque_explora',          step=0.1)
    sp_parque_lleras            = slider_con_rango('Parque Lleras',               'sp_parque_lleras',           step=0.1)
    sp_picocerro_nutibara       = slider_con_rango('Cerro Nutibara',              'sp_picocerro_nutibara',      step=0.1)
    sp_tren_acevedo             = slider_con_rango('Estación Acevedo (Metro)',    'sp_tren_acevedo',            step=0.1)
    sp_plaza_cisneros           = slider_con_rango('Plaza Cisneros',              'sp_plaza_cisneros',          step=0.1)
    sp_segundo_parque_laureles  = slider_con_rango('2do Parque de Laureles',      'sp_segundo_parque_laureles', step=0.1)
    sp_parque_cisneros          = slider_con_rango('Parque Cisneros',             'sp_parque_cisneros',         step=0.1)
    sp_parque_pies_descalzos    = slider_con_rango('Parque Pies Descalzos',       'sp_parque_pies_descalzos',   step=0.1)
    sp_puerta_urbana            = slider_con_rango('Puerta Urbana',               'sp_puerta_urbana',           step=0.1)
    sp_monumento_raza           = slider_con_rango('Monumento a la Raza',         'sp_monumento_raza',          step=0.05)
    sp_parque_47d_71            = slider_con_rango('Parque Calle 47 / Cra 71',    'sp_parque_47d_71',           step=0.1)
    sp_parque_pinocho           = slider_con_rango('Parque Pinocho',              'sp_parque_pinocho',          step=0.1)
    sp_metroestadio             = slider_con_rango('Metroestadio',                'sp_metroestadio',            step=0.05)
    sp_parque_fresa             = slider_con_rango('Parque La Fresa',             'sp_parque_fresa',            step=0.05)
    sp_parque_lineal_presidenta = slider_con_rango('Parque Lineal La Presidenta', 'sp_parque_lineal_presidenta',step=0.1)
    sp_parque_triangulo         = slider_con_rango('Parque El Triángulo',         'sp_parque_triangulo',        step=0.1)
    sp_parque_mangos            = slider_con_rango('Parque Los Mangos',           'sp_parque_mangos',           step=0.1)
    sp_parque_belen             = slider_con_rango('Parque Belén',                'sp_parque_belen',            step=0.05)
    sp_museo_antioquia          = slider_con_rango('Museo de Antioquia',          'sp_museo_antioquia',         step=0.1)

# ------------------------------------------------------------
# 4. Predicción
# ------------------------------------------------------------
if st.button('💰 Predecir precio'):

    datos = {
        'avg_availableRooms':              avg_availableRooms,
        'sizeSqm':                         sizeSqm,
        'maxCapacity':                     maxCapacity,
        'reviewScore':                     reviewScore,
        'reviewCount':                     reviewCount,
        'cat_confort_es':                  cat_confort_es,
        'cat_instalaciones':               cat_instalaciones,
        'cat_limpieza':                    cat_limpieza,
        'cat_personal':                    cat_personal,
        'cat_relacion_calidad_precio':     cat_relacion_calidad_precio,
        'cat_ubicacion':                   cat_ubicacion,
        'cat_wifi_gratis':                 cat_wifi_gratis,
        'fac_traslado_aeropuerto_pago_1':  fac_traslado_aeropuerto_pago_1,
        'fac_recepcion_24h_1':             fac_recepcion_24h_1,
        'fac_restaurante_1':               fac_restaurante_1,
        'fac_aire_acondicionado_1':        fac_aire_acondicionado_1,
        'sp_aero_jmc':                     sp_aero_jmc,
        'sp_aero_olaya_herrera':           sp_aero_olaya_herrera,
        'sp_parque_poblado':               sp_parque_poblado,
        'sp_parque_explora':               sp_parque_explora,
        'sp_parque_lleras':                sp_parque_lleras,
        'sp_picocerro_nutibara':           sp_picocerro_nutibara,
        'sp_tren_acevedo':                 sp_tren_acevedo,
        'sp_plaza_cisneros':               sp_plaza_cisneros,
        'sp_segundo_parque_laureles':      sp_segundo_parque_laureles,
        'sp_parque_cisneros':              sp_parque_cisneros,
        'sp_parque_pies_descalzos':        sp_parque_pies_descalzos,
        'sp_puerta_urbana':                sp_puerta_urbana,
        'sp_monumento_raza':               sp_monumento_raza,
        'sp_parque_47d_71':                sp_parque_47d_71,
        'sp_parque_pinocho':               sp_parque_pinocho,
        'sp_metroestadio':                 sp_metroestadio,
        'sp_parque_fresa':                 sp_parque_fresa,
        'sp_parque_lineal_presidenta':     sp_parque_lineal_presidenta,
        'sp_parque_triangulo':             sp_parque_triangulo,
        'sp_parque_mangos':                sp_parque_mangos,
        'sp_parque_belen':                 sp_parque_belen,
        'sp_museo_antioquia':              sp_museo_antioquia,
    }

    data_preparada = pd.DataFrame([datos])
    data_preparada = data_preparada.reindex(columns=variables, fill_value=0)

    variables_numericas = data_preparada.select_dtypes(include=['float64', 'int64']).columns
    data_preparada[variables_numericas] = min_max_scaler.transform(data_preparada[variables_numericas])

    precio = modelo.predict(data_preparada)[0]

    st.success(f'💰 Precio estimado por noche: **${precio:,.0f} COP**')
    st.info(f'Rango aproximado (±10%): ${precio * 0.9:,.0f} – ${precio * 1.1:,.0f} COP')
