import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime
import pytz

# --- CONFIGURACIÓN ---
st.set_page_config(page_title="Crypto Sniper Auto-Pilot", layout="wide", page_icon="🤖")
st.title("🤖 Crypto Sniper Auto-Pilot (Análisis Continuo)")

tz_bolivia = pytz.timezone('America/La_Paz')

# --- BARRA LATERAL ---
st.sidebar.header("⚙️ Panel de Control")
activos = {
    "Bitcoin (BTC)": "BTC-USD",
    "Solana (SOL)": "SOL-USD",
    "Ethereum (ETH)": "ETH-USD",
    "Ripple (XRP)": "XRP-USD",
    "Dogecoin (DOGE)": "DOGE-USD",
    "Cardano (ADA)": "ADA-USD"
}
seleccion = st.sidebar.selectbox("Activo Vigilado:", list(activos.keys()))
ticker_actual = activos[seleccion]

# --- MODO VIGILANCIA AUTOMÁTICA ---
vigilancia = st.sidebar.checkbox("🚨 Activar Auto-Análisis (Cada 60s)", value=True)
if vigilancia:
    st.markdown("""<meta http-equiv="refresh" content="60">""", unsafe_allow_html=True)
    st.sidebar.success(f"🟢 Sistema Activo: Escaneando...")
else:
    st.sidebar.warning(f"🔴 Sistema Pausado")

# --- 1. MOTOR DE DATOS ---
@st.cache_data(ttl=60) 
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

# --- 2. LÓGICA TÉCNICA ---
def procesar_datos(df):
    if df.empty: return df
    
    # Indicadores
    df['EMA_50'] = df.ta.ema(length=50)
    df['EMA_200'] = df.ta.ema(length=200)
    df['RSI'] = df.ta.rsi(length=14)
    df['ATR'] = df.ta.atr(length=14)
    
    # Contexto para IA
    df['Hora'] = df.index.hour
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    df.dropna(inplace=True)
    return df

# --- 3. CEREBRO IA (EJECUCIÓN SILENCIOSA) ---
def ejecutar_ia_silenciosa(df):
    # Features rápidas y efectivas
    features = ['RSI', 'EMA_50', 'EMA_200', 'ATR', 'Hora', 'Close']
    
    # Entrenar con los últimos 500 datos (muy rápido)
    train = df.iloc[-500:] 
    
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(train[features], train["Target"])
    
    # Predicción actual
    ultimo_dato = df.iloc[-1:][features]
    prediccion = model.predict(ultimo_dato)[0] # 1 (Subir) o 0 (Bajar)
    probabilidad = model.predict_proba(ultimo_dato)[0]
    confianza = max(probabilidad)
    
    return prediccion, confianza

# --- 4. INTERFAZ ---
if st.sidebar.button("Forzar Recarga Manual"): st.cache_data.clear()

df_raw = cargar_datos(ticker_actual)

if not df_raw.empty:
    df = procesar_datos(df_raw)
    
    # --- ANÁLISIS AUTOMÁTICO (YA NO REQUIERE BOTÓN) ---
    prediccion_ia, confianza_ia = ejecutar_ia_silenciosa(df)
    
    # Datos actuales
    ultimo_precio = df['Close'].iloc[-1]
    ema_200 = df['EMA_200'].iloc[-1]
    ema_50 = df['EMA_50'].iloc[-1]
    atr = df['ATR'].iloc[-1]
    rsi = df['RSI'].iloc[-1]
    
    # --- DETERMINAR SEÑAL MAESTRA ---
    # Tendencia Técnica
    tendencia_tecnica = "ALCISTA" if ultimo_precio > ema_200 else "BAJISTA"
    
    # Confluencia: ¿Coinciden Técnica e IA?
    decision_final = "NEUTRO"
    
    if tendencia_tecnica == "ALCISTA" and prediccion_ia == 1:
        decision_final = "COMPRA FUERTE 🚀"
        estilo_caja = "background-color: #d4edda; border-left: 5px solid #28a745; padding: 15px;"
        texto_color = "#155724"
    elif tendencia_tecnica == "BAJISTA" and prediccion_ia == 0:
        decision_final = "VENTA FUERTE 🩸"
        estilo_caja = "background-color: #f8d7da; border-left: 5px solid #dc3545; padding: 15px;"
        texto_color = "#721c24"
    else:
        decision_final = "ESPERAR ✋" # Divergencia
        estilo_caja = "background-color: #fff3cd; border-left: 5px solid #ffc107; padding: 15px;"
        texto_color = "#856404"

    # --- VISUALIZACIÓN ---
    
    # 1. Header KPI
    hora_actual = datetime.now(tz_bolivia).strftime("%H:%M:%S")
    c1, c2 = st.columns([3, 1])
    c1.markdown(f"### {seleccion} <span style='font-size:24px'>${ultimo_precio:,.4f}</span>", unsafe_allow_html=True)
    c2.caption(f"Último escaneo: {hora_actual}")

    # 2. TARJETA DE PLAN DE TRADING (LO MÁS IMPORTANTE)
    st.markdown(f"""
    <div style="{estilo_caja} border-radius: 10px; margin-bottom: 20px;">
        <h2 style="color: {texto_color}; margin:0;">VEREDICTO: {decision_final}</h2>
        <p style="color: {texto_color}; margin:0;">
            <b>IA Confianza:</b> {confianza_ia:.1%} | 
            <b>Tendencia:</b> {tendencia_tecnica} | 
            <b>RSI:</b> {rsi:.1f}
        </p>
    </div>
    """, unsafe_allow_html=True)

    # 3. NIVELES CLAVE (Solo si hay señal clara)
    if "ESPERAR" not in decision_final:
        col_ent, col_sl = st.columns(2)
        with col_ent:
            st.info(f"📍 **Entrada Ideal:** ${ema_50:,.4f}")
        with col_sl:
            # Calculamos Stop Loss dinámico según dirección
            sl_price = ultimo_precio - (atr * 1.5) if prediccion_ia == 1 else ultimo_precio + (atr * 1.5)
            st.error(f"🛡️ **Stop Loss:** ${sl_price:,.4f}")
    
    # 4. GRÁFICO
    df_ver = df.tail(100)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df_ver.index, open=df_ver['Open'], high=df_ver['High'], low=df_ver['Low'], close=df_ver['Close'], name='Precio'))
    fig.add_trace(go.Scatter(x=df_ver.index, y=df_ver['EMA_50'], line=dict(color='cyan', width=1), name="EMA 50 (Entrada)"))
    fig.add_trace(go.Scatter(x=df_ver.index, y=df_ver['EMA_200'], line=dict(color='yellow', width=2), name="EMA 200 (Tendencia)"))
    
    fig.update_layout(template="plotly_dark", height=350, xaxis_rangeslider_visible=False, margin=dict(t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

else:
    st.error("Cargando datos... espera al próximo refresco.")
            
