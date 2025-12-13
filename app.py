import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score
from datetime import datetime, timedelta
import pytz

# --- CONFIGURACIÓN ---
st.set_page_config(page_title="Crypto Sniper AI", layout="wide", page_icon="⚡")
st.title("⚡ Crypto Sniper AI (Multi-Activo)")

tz_bolivia = pytz.timezone('America/La_Paz')

# --- SELECTOR DE MONEDA ---
st.sidebar.header("🎯 Configuración de Activo")
# Diccionario: Nombre Amigable -> Ticker de Yahoo
activos = {
    "Bitcoin (BTC)": "BTC-USD",
    "Solana (SOL)": "SOL-USD",
    "Ethereum (ETH)": "ETH-USD",
    "Dogecoin (DOGE)": "DOGE-USD",
    "Ripple (XRP)": "XRP-USD"
}

seleccion = st.sidebar.selectbox("¿Qué quieres operar hoy?", list(activos.keys()))
ticker_actual = activos[seleccion]

# --- 1. MOTOR DE DATOS INTELIGENTE ---
@st.cache_data(ttl=300) # Se actualiza cada 5 minutos (más rápido para altcoins)
def cargar_datos(ticker):
    # A. Intentar cargar CSV SOLO si es Bitcoin (ya que tienes ese archivo)
    df_hist = pd.DataFrame()
    if ticker == "BTC-USD":
        try:
            df_hist = pd.read_csv("BTCUSD_1h_Combined_Index.csv")
            df_hist['Datetime'] = pd.to_datetime(df_hist['Open time'])
            df_hist.set_index('Datetime', inplace=True)
            df_hist = df_hist[['Open', 'High', 'Low', 'Close', 'Volume']]
            df_hist = df_hist[df_hist.index <= datetime.now()]
        except:
            pass 
    
    # B. Descarga de Yahoo (Universal para cualquier moneda)
    try:
        # Descargamos un periodo largo para tener buen histórico para la IA
        df_yahoo = yf.download(ticker, period="2y", interval="1h")
        
        if isinstance(df_yahoo.columns, pd.MultiIndex):
            df_yahoo.columns = df_yahoo.columns.get_level_values(0)
        df_yahoo.index = pd.to_datetime(df_yahoo.index).tz_localize(None)
    except Exception as e:
        return pd.DataFrame()

    # C. Fusión (Si hay histórico local + yahoo, o solo yahoo)
    if not df_hist.empty and not df_yahoo.empty:
        df_final = pd.concat([df_hist, df_yahoo])
        df_final = df_final[~df_final.index.duplicated(keep='last')]
    elif not df_hist.empty:
        df_final = df_hist
    else:
        df_final = df_yahoo # Para SOL, DOGE, etc., usará esto
        
    df_final.sort_index(inplace=True)
    return df_final

# --- 2. INDICADORES (VOLATILIDAD ADAPTATIVA) ---
def procesar_indicadores(df):
    if df.empty: return df
    
    # Tendencia
    df['EMA_20'] = df.ta.ema(length=20)
    df['EMA_50'] = df.ta.ema(length=50)
    df['EMA_200'] = df.ta.ema(length=200)
    
    # Osciladores
    df['RSI'] = df.ta.rsi(length=14)
    
    # Volatilidad (CRUCIAL PARA SOL/DOGE)
    # Bandas de Bollinger para detectar explosiones
    bb = df.ta.bbands(length=20, std=2)
    df = pd.concat([df, bb], axis=1)
    # Bollinger Band Width (Ancho de banda) - Mide si está por explotar
    df['BB_Width'] = (df['BBU_20_2.0'] - df['BBL_20_2.0']) / df['BBM_20_2.0']

    # Target: 1 si sube
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    df.dropna(inplace=True)
    return df

# --- 3. INTERFAZ ---

if st.sidebar.button("🔄 Actualizar Datos"):
    st.cache_data.clear()

with st.spinner(f'Analizando red de {seleccion}...'):
    df_raw = cargar_datos(ticker_actual)

if not df_raw.empty:
    df = procesar_indicadores(df_raw)
    
    # Header Info
    hora_actual = datetime.now(tz_bolivia).strftime("%H:%M")
    precio = df['Close'].iloc[-1]
    cambio = df['Close'].iloc[-1] - df['Close'].iloc[-2]
    color_p = "green" if cambio > 0 else "red"
    
    col_h1, col_h2 = st.columns([2, 1])
    with col_h1:
        st.markdown(f"### {seleccion}")
        st.markdown(f"<h1 style='color:{color_p}'>${precio:,.4f}</h1>", unsafe_allow_html=True)
    with col_h2:
        st.caption(f"🕒 Datos: {hora_actual}")
        st.caption(f"Velas: {len(df):,}")

    # Gráfico
    st.subheader("Gráfico H1 (Velas de 1 Hora)")
    df_visual = df.tail(100)
    
    fig = go.Figure(data=[go.Candlestick(x=df_visual.index,
                    open=df_visual['Open'], high=df_visual['High'],
                    low=df_visual['Low'], close=df_visual['Close'],
                    name=ticker_actual)])
    
    fig.add_trace(go.Scatter(x=df_visual.index, y=df_visual['EMA_50'], line=dict(color='orange', width=1), name="EMA 50"))
    fig.add_trace(go.Scatter(x=df_visual.index, y=df_visual['BBU_20_2.0'], line=dict(color='gray', width=1, dash='dot'), name="Banda Sup"))
    fig.add_trace(go.Scatter(x=df_visual.index, y=df_visual['BBL_20_2.0'], line=dict(color='gray', width=1, dash='dot'), name="Banda Inf"))
    
    fig.update_layout(template="plotly_dark", height=450, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

    # --- IA ---
    st.write("---")
    
    if st.button(f"🧠 Predecir Movimiento de {ticker_actual}", type="primary"):
        with st.spinner("Escaneando patrones..."):
            # Features (Incluimos BB Width para volatilidad)
            features = ['RSI', 'EMA_20', 'EMA_50', 'Close', 'BB_Width', 'Hora']
            
            train = df.iloc[:-500]
            test = df.iloc[-500:]
            
            model = RandomForestClassifier(n_estimators=150, min_samples_split=50, random_state=42)
            model.fit(train[features], train["Target"])
            
            preds = model.predict(test[features])
            precision = precision_score(test["Target"], preds)
            
            # Predicción Futura
            ultimo = df.iloc[-1:][features]
            prediccion = model.predict(ultimo)[0]
            probs = model.predict_proba(ultimo)[0]
            confianza = max(probs)
            
            # Hora Objetivo
            hora_obj = (df.index[-1] + timedelta(hours=1)).strftime('%H:%M')
            
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Precisión IA", f"{precision:.1%}")
            with c2:
                txt = "LONG (SUBIR) 🚀" if prediccion == 1 else "SHORT (BAJAR) 🩸"
                st.markdown(f"#### Señal: {txt}")
                st.caption(f"Cierre de vela: {hora_obj}")
            with c3:
                st.metric("Confianza", f"{confianza:.1%}")
                
            # Aviso de Volatilidad
            volatilidad = df['BB_Width'].iloc[-1]
            if volatilidad > df['BB_Width'].mean() * 1.5:
                st.warning("⚠️ ¡ALTA VOLATILIDAD DETECTADA! El precio podría moverse fuerte. Usa Stop Loss.")

else:
    st.error("Error cargando datos. Intenta refrescar.")
            
