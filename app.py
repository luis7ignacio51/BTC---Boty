import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime
import pytz
import time

# --- CONFIGURACIÓN ---
st.set_page_config(page_title="Crypto Sniper v9 (Estable)", layout="wide", page_icon="🛡️")
st.title("🛡️ Crypto Sniper v9 (Conexión Estable)")

tz_bolivia = pytz.timezone('America/La_Paz')

# --- GESTIÓN DE MEMORIA (SESSION STATE) ---
# Esto evita que se resetee la moneda al actualizar
if 'activo_seleccionado' not in st.session_state:
    st.session_state.activo_seleccionado = "Bitcoin (BTC)"

# --- BARRA LATERAL ---
st.sidebar.header("⚙️ Panel de Control")
activos = {
    "Bitcoin (BTC)": "BTC-USD",
    "Solana (SOL)": "SOL-USD",
    "Ethereum (ETH)": "ETH-USD",
    "Ripple (XRP)": "XRP-USD",
    "Dogecoin (DOGE)": "DOGE-USD",
    "Cardano (ADA)": "ADA-USD",
    "Chainlink (LINK)": "LINK-USD"
}

# Usamos la memoria para mantener la selección
def actualizar_seleccion():
    st.session_state.activo_seleccionado = st.session_state.selector_key

seleccion = st.sidebar.selectbox(
    "Activo Vigilado:", 
    list(activos.keys()), 
    index=list(activos.keys()).index(st.session_state.activo_seleccionado),
    key="selector_key",
    on_change=actualizar_seleccion
)
ticker_actual = activos[seleccion]

# --- MODO VIGILANCIA (LÓGICA PYTHON) ---
vigilancia = st.sidebar.checkbox("🚨 Activar Auto-Análisis (Loop Infinito)", value=False)
frecuencia = st.sidebar.slider("Frecuencia de Actualización (segundos)", 10, 300, 60)

# --- 1. MOTOR DE DATOS ---
@st.cache_data(ttl=30) # Caché corta
def cargar_datos(ticker):
    df_final = pd.DataFrame()
    nombre_archivo = f"{ticker}.csv"
    
    # Intentar CSV Local
    try:
        if ticker == "BTC-USD":
            df_hist = pd.read_csv("BTCUSD_1h_Combined_Index.csv")
            df_hist['Datetime'] = pd.to_datetime(df_hist['Open time'])
        else:
            df_hist = pd.read_csv(nombre_archivo)
            col_fecha = next((c for c in df_hist.columns if 'date' in c.lower() or 'time' in c.lower()), None)
            if col_fecha: df_hist['Datetime'] = pd.to_datetime(df_hist[col_fecha])

        if 'Datetime' in df_hist.columns:
            df_hist.set_index('Datetime', inplace=True)
            df_hist.rename(columns=lambda x: x.capitalize(), inplace=True)
            cols = [c for c in ['Open', 'High', 'Low', 'Close', 'Volume'] if c in df_hist.columns]
            df_final = df_hist[cols]
            df_final = df_final[df_final.index <= datetime.now()]
    except:
        pass

    # Yahoo Finance
    try:
        df_yahoo = yf.download(ticker, period="2y", interval="1h")
        if isinstance(df_yahoo.columns, pd.MultiIndex):
            df_yahoo.columns = df_yahoo.columns.get_level_values(0)
        df_yahoo.index = pd.to_datetime(df_yahoo.index).tz_localize(None)
        
        if not df_final.empty:
            df_final = pd.concat([df_final, df_yahoo])
            df_final = df_final[~df_final.index.duplicated(keep='last')]
        else:
            df_final = df_yahoo
    except:
        pass

    if not df_final.empty: df_final.sort_index(inplace=True)
    return df_final

# --- 2. PROCESAMIENTO ---
def procesar_datos(df):
    if df.empty: return df
    df['EMA_50'] = df.ta.ema(length=50)
    df['EMA_200'] = df.ta.ema(length=200)
    df['RSI'] = df.ta.rsi(length=14)
    df['ATR'] = df.ta.atr(length=14)
    df['Hora'] = df.index.hour
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df.dropna(inplace=True)
    return df

# --- 3. CEREBRO IA ---
def ejecutar_ia(df):
    features = ['RSI', 'EMA_50', 'EMA_200', 'ATR', 'Hora', 'Close']
    train = df.iloc[-500:] 
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(train[features], train["Target"])
    
    ultimo_dato = df.iloc[-1:][features]
    prediccion = model.predict(ultimo_dato)[0]
    probabilidad = model.predict_proba(ultimo_dato)[0]
    return prediccion, max(probabilidad)

# --- 4. INTERFAZ ---
if st.sidebar.button("Forzar Recarga Manual"): st.cache_data.clear()

# Contenedor principal para actualizar sin parpadeos molestos
placeholder = st.empty()

with placeholder.container():
    df_raw = cargar_datos(ticker_actual)

    if not df_raw.empty:
        df = procesar_datos(df_raw)
        prediccion_ia, confianza_ia = ejecutar_ia(df)
        
        # Variables visuales
        ultimo_precio = df['Close'].iloc[-1]
        ema_200 = df['EMA_200'].iloc[-1]
        ema_50 = df['EMA_50'].iloc[-1]
        atr = df['ATR'].iloc[-1]
        
        # Lógica de decisión
        tendencia = "ALCISTA" if ultimo_precio > ema_200 else "BAJISTA"
        decision = "NEUTRO"
        
        if tendencia == "ALCISTA" and prediccion_ia == 1:
            decision = "COMPRA FUERTE 🚀"
            color_box = "#d4edda" # Verde claro
            color_text = "#155724"
        elif tendencia == "BAJISTA" and prediccion_ia == 0:
            decision = "VENTA FUERTE 🩸"
            color_box = "#f8d7da" # Rojo claro
            color_text = "#721c24"
        else:
            decision = "ESPERAR / RANGO ✋"
            color_box = "#fff3cd" # Amarillo
            color_text = "#856404"

        # --- MOSTRAR RESULTADOS ---
        hora_actual = datetime.now(tz_bolivia).strftime("%H:%M:%S")
        
        c1, c2 = st.columns([3, 1])
        c1.markdown(f"### {seleccion} <span style='font-size:24px'>${ultimo_precio:,.4f}</span>", unsafe_allow_html=True)
        c2.info(f"Actualizado: {hora_actual}")

        st.markdown(f"""
        <div style="background-color: {color_box}; padding: 20px; border-radius: 10px; border-left: 5px solid {color_text}; margin-bottom: 20px;">
            <h2 style="color: {color_text}; margin:0;">{decision}</h2>
            <p style="color: {color_text}; margin:0;">IA Confianza: {confianza_ia:.1%} | Tendencia: {tendencia}</p>
        </div>
        """, unsafe_allow_html=True)

        # Plan de trading
        if "ESPERAR" not in decision:
            c_ent, c_sl = st.columns(2)
            c_ent.success(f"📍 Entrada Ideal (EMA 50): ${ema_50:,.4f}")
            sl_calc = ultimo_precio - (atr*1.5) if prediccion_ia == 1 else ultimo_precio + (atr*1.5)
            c_sl.error(f"🛡️ Stop Loss (ATR): ${sl_calc:,.4f}")

        # Gráfico
        df_ver = df.tail(80)
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=df_ver.index, open=df_ver['Open'], high=df_ver['High'], low=df_ver['Low'], close=df_ver['Close'], name='Precio'))
        fig.add_trace(go.Scatter(x=df_ver.index, y=df_ver['EMA_50'], line=dict(color='cyan', width=1), name="EMA 50"))
        fig.add_trace(go.Scatter(x=df_ver.index, y=df_ver['EMA_200'], line=dict(color='yellow', width=2), name="EMA 200"))
        fig.update_layout(template="plotly_dark", height=350, xaxis_rangeslider_visible=False, margin=dict(t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Cargando datos... si tarda mucho, refresca manualmente.")

# --- LÓGICA DE AUTO-REFRESCO AL FINAL ---
# Esto garantiza que el código se ejecute COMPLETO antes de reiniciar
if vigilancia:
    time.sleep(frecuencia) # Espera X segundos (sin hacer nada)
    st.rerun() # Vuelve a ejecutar el código desde arriba (MANTENIENDO la selección de Solana)
    
