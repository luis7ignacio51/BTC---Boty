import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score
from datetime import datetime, timedelta
import pytz
import numpy as np

# --- CONFIGURACIÓN ---
st.set_page_config(page_title="Crypto Sniper Pro", layout="wide", page_icon="⚡")
st.title("⚡ Crypto Sniper Pro (IA + Análisis Institucional)")

tz_bolivia = pytz.timezone('America/La_Paz')

# --- SELECTOR DE ACTIVO ---
st.sidebar.header("🎯 Configuración de Activo")
activos = {
    "Bitcoin (BTC)": "BTC-USD",
    "Ethereum (ETH)": "ETH-USD",
    "Solana (SOL)": "SOL-USD",
    "Dogecoin (DOGE)": "DOGE-USD",
    "Ripple (XRP)": "XRP-USD",
    "Cardano (ADA)": "ADA-USD"
}

seleccion = st.sidebar.selectbox("Selecciona Criptomoneda:", list(activos.keys()))
ticker_actual = activos[seleccion]

# --- 1. MOTOR DE DATOS ROBUSTO ---
@st.cache_data(ttl=300) # Actualiza cada 5 min
def cargar_datos(ticker):
    df_final = pd.DataFrame()
    
    # A. Intentar cargar CSV local SOLO si es BTC (Tu archivo histórico)
    if ticker == "BTC-USD":
        try:
            df_hist = pd.read_csv("BTCUSD_1h_Combined_Index.csv")
            # Limpieza básica del CSV
            df_hist['Datetime'] = pd.to_datetime(df_hist['Open time'])
            df_hist.set_index('Datetime', inplace=True)
            df_hist = df_hist[['Open', 'High', 'Low', 'Close', 'Volume']]
            # Filtrar fechas futuras erróneas
            df_hist = df_hist[df_hist.index <= datetime.now()]
            df_final = df_hist
        except:
            pass # Si falla, no pasa nada, usamos Yahoo
    
    # B. Descarga de Yahoo Finance (Datos recientes o completos para Altcoins)
    try:
        # Descargamos 2 años de datos horarios
        df_yahoo = yf.download(ticker, period="2y", interval="1h")
        
        # Limpieza de Yahoo (MultiIndex)
        if isinstance(df_yahoo.columns, pd.MultiIndex):
            df_yahoo.columns = df_yahoo.columns.get_level_values(0)
        df_yahoo.index = pd.to_datetime(df_yahoo.index).tz_localize(None)
        
        # Fusión inteligente
        if not df_final.empty:
            df_final = pd.concat([df_final, df_yahoo])
            # Eliminar duplicados priorizando los datos más recientes de Yahoo
            df_final = df_final[~df_final.index.duplicated(keep='last')]
        else:
            df_final = df_yahoo
            
    except Exception as e:
        return pd.DataFrame()

    df_final.sort_index(inplace=True)
    return df_final

# --- 2. INDICADORES TÉCNICOS AVANZADOS (SIN ERRORES) ---
def procesar_indicadores(df):
    if df.empty: return df
    
    # --- A. TENDENCIA ---
    df['EMA_20'] = df.ta.ema(length=20)
    df['EMA_50'] = df.ta.ema(length=50)
    df['EMA_200'] = df.ta.ema(length=200)
    
    # MACD (Cruce de medias): Detecta cambios de tendencia
    # append=True agrega las columnas automáticamente (MACD_12_26_9, MACDh..., MACDs...)
    df.ta.macd(append=True)
    
    # ADX (Fuerza de la tendencia): Si > 25, la tendencia es fuerte
    df.ta.adx(append=True)

    # --- B. MOMENTUM Y VOLUMEN ---
    df['RSI'] = df.ta.rsi(length=14)
    
    # StochRSI (Estocástico del RSI): Más rápido y sensible que el RSI normal
    # Ideal para entradas precisas en Crypto
    df.ta.stochrsi(append=True) 
    
    # MFI (Money Flow Index): Volumen + Precio
    if 'Volume' in df.columns:
        df['MFI'] = df.ta.mfi(length=14)
    else:
        df['MFI'] = 50

    # --- C. VOLATILIDAD (CÁLCULO MANUAL A PRUEBA DE FALLOS) ---
    # Calculamos Bollinger Bands manualmente para evitar el KeyError
    sma_20 = df['Close'].rolling(window=20).mean()
    std_20 = df['Close'].rolling(window=20).std()
    
    df['BB_Upper'] = sma_20 + (std_20 * 2)
    df['BB_Lower'] = sma_20 - (std_20 * 2)
    # BB Width: Qué tan anchas son las bandas (Explosión inminente)
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / sma_20
    
    # ATR: Rango verdadero promedio (para Stop Loss)
    df['ATR'] = df.ta.atr(length=14)

    # --- D. CONTEXTO ---
    df['Hora'] = df.index.hour
    df['DiaSemana'] = df.index.dayofweek
    
    # --- E. TARGET ---
    # 1 si sube, 0 si baja
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    # Limpiar nulos generados por indicadores (especialmente EMA 200)
    df.dropna(inplace=True)
    return df

# --- 3. INTERFAZ Y VISUALIZACIÓN ---

# Botón de pánico para recargar
if st.sidebar.button("🔄 Forzar Recarga"):
    st.cache_data.clear()

with st.spinner(f'Conectando nodos para {ticker_actual}...'):
    df_raw = cargar_datos(ticker_actual)

if not df_raw.empty:
    df = procesar_indicadores(df_raw)
    
    # --- KPI HEADER ---
    ultimo_precio = df['Close'].iloc[-1]
    cambio = df['Close'].iloc[-1] - df['Close'].iloc[-2]
    color_c = "green" if cambio > 0 else "red"
    hora_bolivia = datetime.now(tz_bolivia).strftime("%H:%M")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown(f"### {seleccion}")
        st.markdown(f"<h1 style='margin:0; color:{color_c}'>${ultimo_precio:,.4f}</h1>", unsafe_allow_html=True)
        st.caption(f"Cambio última hora: {cambio:+.4f}")
    with col2:
        st.info(f"🕒 Hora: {hora_bolivia}\n\n📊 Velas: {len(df)}")

    # --- GRÁFICO INTERACTIVO ---
    st.subheader("Análisis Técnico (1 Hora)")
    df_ver = df.tail(120)
    
    fig = go.Figure(data=[go.Candlestick(x=df_ver.index,
                    open=df_ver['Open'], high=df_ver['High'],
                    low=df_ver['Low'], close=df_ver['Close'],
                    name=ticker_actual)])
    
    # Agregamos EMAs clave
    fig.add_trace(go.Scatter(x=df_ver.index, y=df_ver['EMA_50'], line=dict(color='cyan', width=1), name="EMA 50"))
    fig.add_trace(go.Scatter(x=df_ver.index, y=df_ver['EMA_200'], line=dict(color='yellow', width=1), name="EMA 200 (Tendencia)"))
    
    # Agregamos Bandas Bollinger (Sutiles)
    fig.add_trace(go.Scatter(x=df_ver.index, y=df_ver['BB_Upper'], line=dict(color='gray', width=1, dash='dot'), name="Banda Sup"))
    fig.add_trace(go.Scatter(x=df_ver.index, y=df_ver['BB_Lower'], line=dict(color='gray', width=1, dash='dot'), name="Banda Inf"))

    fig.update_layout(template="plotly_dark", height=450, xaxis_rangeslider_visible=False, margin=dict(t=30))
    st.plotly_chart(fig, use_container_width=True)

    # --- SECCIÓN DE INTELIGENCIA ARTIFICIAL ---
    st.write("---")
    st.markdown("## 🧠 Cerebro Predictivo (AI)")
    
    if st.button("Ejecutar Análisis Completo", type="primary"):
        with st.spinner("Entrenando modelos y evaluando indicadores..."):
            
            # 1. Definir Features (Variables que mira la IA)
            # Buscamos dinámicamente las columnas de MACD y StochRSI porque sus nombres varían
            cols_macd = [c for c in df.columns if "MACD" in c]
            cols_stoch = [c for c in df.columns if "STOCH" in c]
            cols_adx = [c for c in df.columns if "ADX" in c or "DMP" in c or "DMN" in c]
            
            features_base = ['RSI', 'MFI', 'EMA_20', 'EMA_50', 'BB_Width', 'ATR', 'Hora', 'Close']
            features = features_base + cols_macd + cols_stoch + cols_adx
            
            # Filtrar solo las que existen realmente en el DF
            features = [f for f in features if f in df.columns]

            # 2. Entrenar Modelo
            train = df.iloc[:-500]
            test = df.iloc[-500:]
            
            model = RandomForestClassifier(n_estimators=200, min_samples_split=50, random_state=42)
            model.fit(train[features], train["Target"])
            
            # 3. Métricas y Predicción
            preds = model.predict(test[features])
            precision = precision_score(test["Target"], preds)
            
            ultimo_dato = df.iloc[-1:][features]
            prediccion = model.predict(ultimo_dato)[0]
            probs = model.predict_proba(ultimo_dato)[0]
            confianza = max(probs)
            
            hora_cierre = (df.index[-1] + timedelta(hours=1)).strftime('%H:%M')

            # 4. Mostrar Resultados
            col_res1, col_res2, col_res3 = st.columns(3)
            
            with col_res1:
                st.metric("Precisión Histórica", f"{precision:.1%}")
                st.caption("Acierto en las últimas 500 horas")
            
            with col_res2:
                direccion = "ALCISTA (SUBIR) 🚀" if prediccion == 1 else "BAJISTA (BAJAR) 📉"
                color_bg = "green" if prediccion == 1 else "red"
                st.markdown(f"<h3 style='color:{color_bg}'>{direccion}</h3>", unsafe_allow_html=True)
                st.write(f"Para el cierre de las: **{hora_cierre}**")
                
            with col_res3:
                st.metric("Confianza IA", f"{confianza:.1%}")
                if confianza < 0.55:
                    st.warning("Mercado Indeciso ⚠️")
                else:
                    st.success("Señal Clara ✅")

            # --- 5. EXPLICABILIDAD (FEATURE IMPORTANCE) ---
            st.write("---")
            st.subheader("¿Qué indicadores definieron esta señal?")
            st.caption("Este gráfico muestra a qué le dio más importancia la IA para tomar la decisión:")
            
            importances = pd.DataFrame({
                'Indicador': features,
                'Importancia': model.feature_importances_
            }).sort_values(by='Importancia', ascending=True)
            
            # Filtramos para mostrar solo los 10 más importantes si hay muchos
            if len(importances) > 15:
                importances = importances.tail(15)

            fig_imp = go.Figure(go.Bar(
                x=importances['Importancia'],
                y=importances['Indicador'],
                orientation='h',
                marker=dict(color='#F7931A') # Color Bitcoin
            ))
            fig_imp.update_layout(height=400, margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(fig_imp, use_container_width=True)
            
            # Interpretación textual
            top_ind = importances.iloc[-1]['Indicador']
            st.info(f"💡 **Interpretación:** El indicador **{top_ind}** fue el factor decisivo hoy. La IA está priorizando este dato sobre los demás.")

else:
    st.error("No se pudieron cargar datos. Intenta refrescar la página.")
    
