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
st.set_page_config(page_title="Crypto Sniper v7", layout="wide", page_icon="🎯")
st.title("🎯 Crypto Sniper v7 (Vigilancia + Niveles de Entrada)")

tz_bolivia = pytz.timezone('America/La_Paz')

# --- BARRA LATERAL ---
st.sidebar.header("⚙️ Configuración")
activos = {
    "Bitcoin (BTC)": "BTC-USD",
    "Solana (SOL)": "SOL-USD",
    "Ethereum (ETH)": "ETH-USD",
    "Ripple (XRP)": "XRP-USD",
    "Dogecoin (DOGE)": "DOGE-USD",
    "Cardano (ADA)": "ADA-USD"
}
seleccion = st.sidebar.selectbox("Activo:", list(activos.keys()))
ticker_actual = activos[seleccion]

# --- MODO VIGILANCIA (AUTO-REFRESH) ---
# Esto hace que la página se actualice sola cada 60 segundos
vigilancia = st.sidebar.checkbox("🚨 Activar Modo Vigilancia (Auto-Refresco)")
if vigilancia:
    # Inyectamos código HTML para refrescar la página
    st.markdown(
        """
        <meta http-equiv="refresh" content="60">
        """,
        unsafe_allow_html=True
    )
    st.sidebar.warning(f"🔄 Actualizando cada 60s...")

# --- 1. MOTOR DE DATOS ---
@st.cache_data(ttl=60) # Caché corta de 1 minuto para el modo vigilancia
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
    df['EMA_50'] = df.ta.ema(length=50)   # Soporte Dinámico (Entrada ideal)
    df['EMA_200'] = df.ta.ema(length=200) # Tendencia
    df['RSI'] = df.ta.rsi(length=14)
    df['ATR'] = df.ta.atr(length=14)      # Para Stop Loss
    
    # Señales Técnicas
    df['Senal'] = 0
    # Compra: Precio encima de EMA200 y RSI bajo (sobrevendido en tendencia alcista)
    cond_buy = (df['Close'] > df['EMA_200']) & (df['RSI'] < 45)
    df.loc[cond_buy, 'Senal'] = 1
    # Venta: Precio debajo de EMA200 y RSI alto (sobrecomprado en tendencia bajista)
    cond_sell = (df['Close'] < df['EMA_200']) & (df['RSI'] > 55)
    df.loc[cond_sell, 'Senal'] = -1

    # Features para IA
    df['Hora'] = df.index.hour
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    df.dropna(inplace=True)
    return df

# --- 3. INTERFAZ ---
if st.sidebar.button("Forzar Actualización Manual"): st.cache_data.clear()

with st.spinner('Escaneando mercado...'):
    df_raw = cargar_datos(ticker_actual)

if not df_raw.empty:
    df = procesar_datos(df_raw)
    
    # --- HEADER CON RELOJ (SOLUCIÓN AL PROBLEMA 1) ---
    ultimo = df['Close'].iloc[-1]
    hora_actual = datetime.now(tz_bolivia).strftime("%H:%M:%S")
    color_p = "green" if df['Close'].iloc[-1] > df['Close'].iloc[-2] else "red"
    
    c1, c2 = st.columns([3, 1])
    c1.markdown(f"### {seleccion} <span style='color:{color_p}'>${ultimo:,.4f}</span>", unsafe_allow_html=True)
    
    # Aquí mostramos la hora explícitamente
    c2.markdown(f"""
    <div style='text-align: right; font-size: 14px; color: gray;'>
        Actualizado: <b>{hora_actual}</b><br>
        (Hora Bolivia)
    </div>
    """, unsafe_allow_html=True)

    # --- GRÁFICO ---
    df_ver = df.tail(100)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df_ver.index, open=df_ver['Open'], high=df_ver['High'], low=df_ver['Low'], close=df_ver['Close'], name='Precio'))
    fig.add_trace(go.Scatter(x=df_ver.index, y=df_ver['EMA_50'], line=dict(color='cyan', width=1), name="EMA 50 (Zona Entrada)"))
    fig.add_trace(go.Scatter(x=df_ver.index, y=df_ver['EMA_200'], line=dict(color='yellow', width=2), name="EMA 200 (Tendencia)"))
    
    # Marcas de Señales Pasadas
    buys = df_ver[df_ver['Senal'] == 1]
    sells = df_ver[df_ver['Senal'] == -1]
    fig.add_trace(go.Scatter(x=buys.index, y=buys['Low'], mode='markers', marker=dict(symbol='triangle-up', size=10, color='green'), name='Señal Compra'))
    fig.add_trace(go.Scatter(x=sells.index, y=sells['High'], mode='markers', marker=dict(symbol='triangle-down', size=10, color='red'), name='Señal Venta'))
    
    fig.update_layout(template="plotly_dark", height=400, xaxis_rangeslider_visible=False, margin=dict(t=30, b=0))
    st.plotly_chart(fig, use_container_width=True)

    # --- SECCIÓN DE ESTRATEGIA (SOLUCIÓN AL PROBLEMA 2) ---
    st.write("---")
    col_ia, col_plan = st.columns([1, 2])
    
    with col_ia:
        st.subheader("🤖 Análisis IA")
        if st.button("Analizar Ahora", type="primary"):
            # Entrenamiento rápido
            features = ['RSI', 'EMA_50', 'EMA_200', 'ATR', 'Hora', 'Close']
            train = df.iloc[:-500]
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(train[features], train["Target"])
            
            ultimo_dato = df.iloc[-1:][features]
            prediccion = model.predict(ultimo_dato)[0]
            probs = model.predict_proba(ultimo_dato)[0]
            
            dir_txt = "SUBIR 🟢" if prediccion == 1 else "BAJAR 🔴"
            st.metric("La IA predice:", dir_txt)
            st.caption(f"Confianza: {max(probs):.1%}")
            
            if max(probs) < 0.55:
                st.warning("Mercado Indeciso")

    with col_plan:
        st.subheader("📋 Plan de Trading Sugerido")
        # Cálculos de Precios Ideales
        ema_50 = df['EMA_50'].iloc[-1]
        atr = df['ATR'].iloc[-1]
        precio_actual = df['Close'].iloc[-1]
        
        # Lógica de sugerencia
        tendencia = "ALCISTA" if precio_actual > df['EMA_200'].iloc[-1] else "BAJISTA"
        
        st.info(f"Tendencia General: **{tendencia}** (vs EMA 200)")
        
        c_p1, c_p2 = st.columns(2)
        
        if tendencia == "ALCISTA":
            with c_p1:
                st.markdown("#### 🟢 Si buscas COMPRAS (Long)")
                st.write(f"**Precio Ideal de Entrada:** ${ema_50:,.4f}")
                st.caption("Esperar retroceso a la línea Cyan (EMA 50)")
            with c_p2:
                stop_loss = precio_actual - (atr * 1.5)
                st.write(f"**Stop Loss Sugerido:** ${stop_loss:,.4f}")
                st.caption("Basado en volatilidad ATR")
                
        else: # Tendencia Bajista
            with c_p1:
                st.markdown("#### 🔴 Si buscas VENTAS (Short)")
                st.write(f"**Precio Ideal de Entrada:** ${ema_50:,.4f}")
                st.caption("Esperar rebote a la línea Cyan (EMA 50)")
            with c_p2:
                stop_loss = precio_actual + (atr * 1.5)
                st.write(f"**Stop Loss Sugerido:** ${stop_loss:,.4f}")
                st.caption("Basado en volatilidad ATR")

else:
    st.error("Esperando datos... Si es la primera vez, dale a 'Recargar'.")
            
