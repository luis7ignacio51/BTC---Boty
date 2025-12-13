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
st.set_page_config(page_title="Crypto Sniper Visual", layout="wide", page_icon="🎯")
st.title("🎯 Crypto Sniper Visual (Detección de Entradas)")

tz_bolivia = pytz.timezone('America/La_Paz')

# --- SELECTOR ---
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

# --- 1. MOTOR DE DATOS ---
@st.cache_data(ttl=300) 
def cargar_datos(ticker):
    df_final = pd.DataFrame()
    nombre_archivo = f"{ticker}.csv"
    
    # Intentar CSV Local
    try:
        # Caso especial BTC
        if ticker == "BTC-USD":
            df_hist = pd.read_csv("BTCUSD_1h_Combined_Index.csv")
            df_hist['Datetime'] = pd.to_datetime(df_hist['Open time'])
        else:
            df_hist = pd.read_csv(nombre_archivo)
            # Buscar columna de fecha
            col_fecha = next((c for c in df_hist.columns if 'date' in c.lower() or 'time' in c.lower()), None)
            if col_fecha: df_hist['Datetime'] = pd.to_datetime(df_hist[col_fecha])

        if 'Datetime' in df_hist.columns:
            df_hist.set_index('Datetime', inplace=True)
            df_hist.rename(columns=lambda x: x.capitalize(), inplace=True)
            cols = [c for c in ['Open', 'High', 'Low', 'Close', 'Volume'] if c in df_hist.columns]
            df_final = df_hist[cols]
            # Filtro de futuro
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

# --- 2. LÓGICA DE SEÑALES (EL CEREBRO DEL SNIPER) ---
def procesar_datos_sniper(df):
    if df.empty: return df
    
    # Indicadores Clave
    df['EMA_50'] = df.ta.ema(length=50)
    df['EMA_200'] = df.ta.ema(length=200) # Filtro de Tendencia Mayor
    df['RSI'] = df.ta.rsi(length=14)
    df.ta.stochrsi(append=True) # StochRSI para entradas finas
    df.ta.adx(append=True)      # Fuerza
    
    # Volatilidad
    df['ATR'] = df.ta.atr(length=14)
    
    # --- DETECCIÓN DE PUNTOS DE ENTRADA (LÓGICA TÉCNICA) ---
    # Señal 1 (Compra): Precio > EMA200 (Tendencia Alcista) Y (RSI < 45 O StochRSI < 0.2) (Retroceso)
    # Señal -1 (Venta): Precio < EMA200 (Tendencia Bajista) Y (RSI > 55 O StochRSI > 0.8) (Rebote)
    
    df['Senal_Tecnica'] = 0
    
    # Regla de Compra (Buy the Dip)
    cond_buy = (df['Close'] > df['EMA_200']) & (df['Close'] > df['EMA_50']) & (df['RSI'] < 50)
    df.loc[cond_buy, 'Senal_Tecnica'] = 1
    
    # Regla de Venta (Sell the Rally)
    cond_sell = (df['Close'] < df['EMA_200']) & (df['Close'] < df['EMA_50']) & (df['RSI'] > 50)
    df.loc[cond_sell, 'Senal_Tecnica'] = -1

    # Contexto para IA
    df['Hora'] = df.index.hour
    df['DiaSemana'] = df.index.dayofweek
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    df.dropna(inplace=True)
    return df

# --- 3. INTERFAZ VISUAL ---
if st.sidebar.button("🔄 Recargar"): st.cache_data.clear()

with st.spinner('Escaneando mercado...'):
    df_raw = cargar_datos(ticker_actual)

if not df_raw.empty:
    df = procesar_datos_sniper(df_raw)
    
    # Header
    ultimo = df['Close'].iloc[-1]
    previo = df['Close'].iloc[-2]
    color = "green" if ultimo > previo else "red"
    
    c1, c2 = st.columns([3, 1])
    c1.markdown(f"### {seleccion} <span style='color:{color}'>${ultimo:,.4f}</span>", unsafe_allow_html=True)
    
    # --- GRÁFICO CON SEÑALES VISUALES ---
    st.subheader("Gráfico de Entradas (Sniper Mode)")
    
    df_ver = df.tail(150) # Ver últimas 150 horas
    
    fig = go.Figure()
    
    # Velas
    fig.add_trace(go.Candlestick(x=df_ver.index, open=df_ver['Open'], high=df_ver['High'], 
                                 low=df_ver['Low'], close=df_ver['Close'], name='Precio'))
    
    # EMAs
    fig.add_trace(go.Scatter(x=df_ver.index, y=df_ver['EMA_200'], line=dict(color='yellow', width=2), name="EMA 200 (Tendencia)"))
    
    # --- PINTAR PUNTOS DE ENTRADA ---
    # Filtramos donde hubo señal de compra
    buys = df_ver[df_ver['Senal_Tecnica'] == 1]
    sells = df_ver[df_ver['Senal_Tecnica'] == -1]
    
    # Triángulos Verdes (Compra) - Se ponen un poco debajo de la vela
    fig.add_trace(go.Scatter(
        x=buys.index, y=buys['Low'] - (buys['ATR']*0.5), # Offset visual
        mode='markers', marker=dict(symbol='triangle-up', size=10, color='#00FF00'),
        name='Posible Compra'
    ))
    
    # Triángulos Rojos (Venta) - Se ponen un poco arriba de la vela
    fig.add_trace(go.Scatter(
        x=sells.index, y=sells['High'] + (sells['ATR']*0.5), # Offset visual
        mode='markers', marker=dict(symbol='triangle-down', size=10, color='#FF0000'),
        name='Posible Venta'
    ))

    fig.update_layout(template="plotly_dark", height=500, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

    # --- IA CONFIRMATORIA ---
    st.write("---")
    if st.button("🧠 Analizar Señal Actual con IA", type="primary"):
        with st.spinner("La IA está validando la estructura..."):
            
            # Features
            features = ['RSI', 'EMA_50', 'EMA_200', 'ATR', 'Hora', 'Close']
            # Agregar columnas dinámicas si existen
            extra_cols = [c for c in df.columns if 'STOCH' in c or 'ADX' in c]
            features += extra_cols
            features = [f for f in features if f in df.columns]

            # Entrenar
            train = df.iloc[:-500]
            test = df.iloc[-500:]
            model = RandomForestClassifier(n_estimators=200, min_samples_split=50, random_state=42)
            model.fit(train[features], train["Target"])
            
            # Predecir
            ultimo_dato = df.iloc[-1:][features]
            prediccion = model.predict(ultimo_dato)[0]
            probs = model.predict_proba(ultimo_dato)[0]
            confianza = max(probs)
            precision = precision_score(test["Target"], model.predict(test[features]))

            # Lógica de Confluencia
            tecnica = df['Senal_Tecnica'].iloc[-1] # 1, -1 o 0
            
            # --- RESULTADO FINAL ---
            c1, c2, c3 = st.columns(3)
            
            # Columna 1: Análisis Técnico
            with c1:
                st.markdown("#### 1. Estructura Técnica")
                if tecnica == 1:
                    st.success("ZONA DE COMPRA (Dip en Tendencia)")
                elif tecnica == -1:
                    st.error("ZONA DE VENTA (Rebote Bajista)")
                else:
                    st.info("NEUTRO (Esperar)")

            # Columna 2: Opinión de la IA
            with c2:
                st.markdown("#### 2. Confirmación IA")
                dir_txt = "ALCISTA 🟢" if prediccion == 1 else "BAJISTA 🔴"
                st.metric("Predicción", dir_txt)
                st.caption(f"Confianza: {confianza:.1%}")

            # Columna 3: VEREDICTO FINAL
            with c3:
                st.markdown("#### 3. Veredicto Sniper")
                
                # Solo hay disparo si Técnica + IA coinciden
                if (tecnica == 1 and prediccion == 1):
                    st.markdown("## ✅ EJECUTAR LONG")
                    st.caption("Alta probabilidad")
                elif (tecnica == -1 and prediccion == 0):
                    st.markdown("## ✅ EJECUTAR SHORT")
                    st.caption("Alta probabilidad")
                elif tecnica != 0:
                    st.warning("⚠️ DIVERGENCIA (Riesgo alto)")
                    st.caption("Técnico e IA no coinciden. Mejor no operar.")
                else:
                    st.markdown("## 💤 ESPERAR")
                    st.caption("No hay setup claro")

else:
    st.error("Error de datos. Recarga.")
