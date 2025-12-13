import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score
from datetime import datetime
import pytz

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(page_title="Bitcoin AI Hunter", layout="wide", page_icon="₿")
st.title("₿ Bitcoin AI Hunter (Análisis de Volumen + Tendencia)")

# --- 1. MOTOR DE DATOS (HÍBRIDO: CSV + YAHOO) ---
@st.cache_data(ttl=900) # Se actualiza cada 15 min
def cargar_datos_btc():
    # A. Cargar Histórico (Tu archivo CSV)
    df_hist = pd.DataFrame()
    try:
        df_hist = pd.read_csv("BTCUSD_1h_Combined_Index.csv")
        # Tu CSV tiene columna 'Open time', la convertimos a índice
        df_hist['Datetime'] = pd.to_datetime(df_hist['Open time'])
        df_hist.set_index('Datetime', inplace=True)
        
        # Limpiamos y seleccionamos columnas clave
        df_hist = df_hist[['Open', 'High', 'Low', 'Close', 'Volume']]
        # El CSV puede tener fechas futuras/raras, filtramos errores
        df_hist = df_hist[df_hist.index <= datetime.now()] 
        
    except Exception:
        pass # Si falla, seguimos solo con Yahoo

    # B. Cargar Datos Recientes (Yahoo Finance en Vivo)
    try:
        # Descargamos últimos 7 días con intervalos de 1h y 1m para tener lo último de lo último
        df_yahoo = yf.download("BTC-USD", period="2y", interval="1h")
        
        # Limpieza estándar de Yahoo
        if isinstance(df_yahoo.columns, pd.MultiIndex):
            df_yahoo.columns = df_yahoo.columns.get_level_values(0)
        df_yahoo.index = pd.to_datetime(df_yahoo.index).tz_localize(None)
        
    except Exception:
        df_yahoo = pd.DataFrame()

    # C. Fusionar Cerebros
    if not df_hist.empty and not df_yahoo.empty:
        # Combinamos y quitamos duplicados
        df_final = pd.concat([df_hist, df_yahoo])
        df_final = df_final[~df_final.index.duplicated(keep='last')]
    elif not df_hist.empty:
        df_final = df_hist
    else:
        df_final = df_yahoo
        
    df_final.sort_index(inplace=True)
    return df_final

# --- 2. INDICADORES "CRYPTO-CALIBRATED" ---
def procesar_indicadores_btc(df):
    if df.empty: return df
    
    # 1. TENDENCIA (EMAs)
    # En Cripto usamos EMAs más rápidas para reaccionar antes
    df['EMA_20'] = df.ta.ema(length=20)
    df['EMA_50'] = df.ta.ema(length=50)
    df['EMA_200'] = df.ta.ema(length=200) # La "Madre" de las tendencias
    
    # 2. MOMENTUM Y VOLUMEN (CRUCIAL PARA BTC)
    df['RSI'] = df.ta.rsi(length=14)
    
    # MFI (Money Flow Index): El "RSI del Volumen". 
    # Detecta cuando entra dinero real ("Ballenas").
    if 'Volume' in df.columns:
        df['MFI'] = df.ta.mfi(length=14)
    else:
        df['MFI'] = 50 # Valor neutro si no hay volumen
        
    # 3. VOLATILIDAD (ATR)
    # Bitcoin explota, el ATR nos dice cuándo va a explotar
    df['ATR'] = df.ta.atr(length=14)
    
    # 4. CONTEXTO
    df['Hora'] = df.index.hour
    df['DiaSemana'] = df.index.dayofweek
    
    # 5. TARGET (OBJETIVO)
    # Predecir si la PRÓXIMA vela cierra más alto
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    df.dropna(inplace=True)
    return df

# --- 3. INTERFAZ VISUAL ---
st.sidebar.header("Panel de Control")
if st.sidebar.button("🔄 Refrescar Mercado"):
    st.cache_data.clear()

with st.spinner('Conectando con la Blockchain... (Cargando datos)'):
    df_raw = cargar_datos_btc()

if not df_raw.empty:
    df = procesar_indicadores_btc(df_raw)
    
    # KPI Principal
    precio_actual = df['Close'].iloc[-1]
    variacion = df['Close'].iloc[-1] - df['Close'].iloc[-2]
    color_var = "green" if variacion > 0 else "red"
    
    st.markdown(f"## Bitcoin (BTC/USD): **${precio_actual:,.2f}** <span style='color:{color_var}; font-size:20px'>({variacion:+.2f})</span>", unsafe_allow_html=True)
    
    # --- GRÁFICO ---
    df_visual = df.tail(150) # Últimas 150 horas
    
    fig = go.Figure(data=[go.Candlestick(x=df_visual.index,
                    open=df_visual['Open'], high=df_visual['High'],
                    low=df_visual['Low'], close=df_visual['Close'],
                    name="BTC")])
    
    # Añadir EMAs
    fig.add_trace(go.Scatter(x=df_visual.index, y=df_visual['EMA_50'], line=dict(color='cyan', width=1), name="EMA 50"))
    fig.add_trace(go.Scatter(x=df_visual.index, y=df_visual['EMA_200'], line=dict(color='yellow', width=1), name="EMA 200 (Tendencia Mayor)"))
    
    fig.update_layout(template="plotly_dark", height=500, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)
    
    # --- CEREBRO INTELIGENTE ---
    st.write("---")
    c1, c2 = st.columns([1, 2])
    
    with c1:
        st.subheader("🤖 Crypto-Predicción")
        st.caption("Entrenando IA con datos de Volumen y Volatilidad...")
        
        if st.button("Analizar Siguiente Movimiento", type="primary"):
            with st.spinner("Analizando flujo de órdenes..."):
                # Variables (Features) adaptadas a BTC
                features = ['RSI', 'MFI', 'EMA_20', 'EMA_50', 'ATR', 'Volume', 'Hora', 'Close', 'Open']
                
                # Entrenar (Usamos todo menos las últimas 500h para test)
                train = df.iloc[:-500]
                test = df.iloc[-500:]
                
                model = RandomForestClassifier(n_estimators=200, min_samples_split=50, random_state=42)
                model.fit(train[features], train["Target"])
                
                # Resultados
                preds = model.predict(test[features])
                precision = precision_score(test["Target"], preds)
                
                ultimo_dato = df.iloc[-1:][features]
                prediccion = model.predict(ultimo_dato)
                probs = model.predict_proba(ultimo_dato)[0]
                confianza = max(probs)
                
                # Mostrar
                st.metric("Precisión Histórica", f"{precision:.2%}")
                
                direccion = "LONG (SUBIR) 🚀" if prediccion[0] == 1 else "SHORT (BAJAR) 🩸"
                st.markdown(f"### Señal: {direccion}")
                
                if confianza > 0.60:
                    st.success(f"Confianza Alta: {confianza:.0%}")
                else:
                    st.warning(f"Confianza Baja ({confianza:.0%}). Mercado indeciso.")

    with c2:
        st.info("💡 **Estrategia BTC:** Esta IA usa el **MFI (Money Flow Index)**. Si el MFI sube junto con el precio, es una subida real. Si el precio sube pero el MFI baja, es una trampa.")

else:
    st.error("No se encontraron datos. Por favor sube 'BTCUSD_1h_Combined_Index.csv' a GitHub.")
