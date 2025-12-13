import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score
from datetime import datetime, timedelta
import pytz

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(page_title="Bitcoin AI Hunter v2", layout="wide", page_icon="₿")
st.title("₿ Bitcoin AI Hunter (v2.0)")

# Definimos Zona Horaria de Bolivia para los relojes
tz_bolivia = pytz.timezone('America/La_Paz')

# --- 1. MOTOR DE DATOS ---
@st.cache_data(ttl=900) # Auto-refresh cada 15 min
def cargar_datos_btc():
    # A. Cargar Histórico CSV
    df_hist = pd.DataFrame()
    try:
        df_hist = pd.read_csv("BTCUSD_1h_Combined_Index.csv")
        df_hist['Datetime'] = pd.to_datetime(df_hist['Open time'])
        df_hist.set_index('Datetime', inplace=True)
        df_hist = df_hist[['Open', 'High', 'Low', 'Close', 'Volume']]
        # Filtramos fechas futuras erróneas del CSV
        df_hist = df_hist[df_hist.index <= datetime.now()]
    except Exception:
        pass 

    # B. Cargar Yahoo Finance
    try:
        df_yahoo = yf.download("BTC-USD", period="2y", interval="1h")
        if isinstance(df_yahoo.columns, pd.MultiIndex):
            df_yahoo.columns = df_yahoo.columns.get_level_values(0)
        df_yahoo.index = pd.to_datetime(df_yahoo.index).tz_localize(None)
    except Exception:
        df_yahoo = pd.DataFrame()

    # C. Fusión
    if not df_hist.empty and not df_yahoo.empty:
        df_final = pd.concat([df_hist, df_yahoo])
        df_final = df_final[~df_final.index.duplicated(keep='last')]
    elif not df_hist.empty:
        df_final = df_hist
    else:
        df_final = df_yahoo
        
    df_final.sort_index(inplace=True)
    return df_final

# --- 2. INDICADORES ---
def procesar_indicadores_btc(df):
    if df.empty: return df
    
    # Tendencia
    df['EMA_20'] = df.ta.ema(length=20)
    df['EMA_50'] = df.ta.ema(length=50)
    df['EMA_200'] = df.ta.ema(length=200)
    
    # Momentum y Volumen
    df['RSI'] = df.ta.rsi(length=14)
    if 'Volume' in df.columns:
        df['MFI'] = df.ta.mfi(length=14)
    else:
        df['MFI'] = 50
        
    # Volatilidad
    df['ATR'] = df.ta.atr(length=14)
    
    # Contexto Temporal
    df['Hora'] = df.index.hour
    df['DiaSemana'] = df.index.dayofweek
    
    # Target: Predecir si la PRÓXIMA vela cierra más alto
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    df.dropna(inplace=True)
    return df

# --- 3. INTERFAZ VISUAL ---

# Botón de recarga manual
if st.sidebar.button("🔄 Forzar Actualización Ahora"):
    st.cache_data.clear()

with st.spinner('Conectando con el mercado...'):
    df_raw = cargar_datos_btc()

if not df_raw.empty:
    df = procesar_indicadores_btc(df_raw)
    
    # --- RELOJ DE ACTUALIZACIÓN (NUEVO) ---
    hora_actual = datetime.now(tz_bolivia).strftime("%H:%M:%S")
    st.markdown(f"""
    <div style='background-color: #1E1E1E; padding: 10px; border-radius: 5px; border-left: 5px solid #F7931A;'>
        🕒 <b>Última actualización de datos:</b> {hora_actual} (Hora Bolivia)
    </div>
    """, unsafe_allow_html=True)
    
    # KPI Precio
    precio_actual = df['Close'].iloc[-1]
    st.metric("Precio Actual Bitcoin", f"${precio_actual:,.2f}")
    
    # --- GRÁFICO ---
    df_visual = df.tail(100)
    fig = go.Figure(data=[go.Candlestick(x=df_visual.index,
                    open=df_visual['Open'], high=df_visual['High'],
                    low=df_visual['Low'], close=df_visual['Close'],
                    name="BTC")])
    fig.add_trace(go.Scatter(x=df_visual.index, y=df_visual['EMA_50'], line=dict(color='cyan', width=1), name="EMA 50"))
    fig.update_layout(template="plotly_dark", height=400, xaxis_rangeslider_visible=False, margin=dict(t=30))
    st.plotly_chart(fig, use_container_width=True)
    
    # --- CEREBRO INTELIGENTE ---
    st.write("---")
    st.subheader("🤖 Predicción de Inteligencia Artificial")
    
    if st.button("Analizar Siguiente Vela", type="primary"):
        with st.spinner("La IA está calculando probabilidades..."):
            features = ['RSI', 'MFI', 'EMA_20', 'EMA_50', 'ATR', 'Volume', 'Hora', 'Close']
            
            # Entrenar
            train = df.iloc[:-500]
            test = df.iloc[-500:]
            model = RandomForestClassifier(n_estimators=200, min_samples_split=50, random_state=42)
            model.fit(train[features], train["Target"])
            
            # Predecir
            ultimo_dato = df.iloc[-1:][features]
            prediccion = model.predict(ultimo_dato)
            probs = model.predict_proba(ultimo_dato)[0]
            confianza = max(probs)
            
            # --- CÁLCULO DE LA VELA OBJETIVO (NUEVO) ---
            # Tomamos la hora del último dato y sumamos 1 hora
            hora_ultimo_dato = df.index[-1]
            hora_objetivo = hora_ultimo_dato + timedelta(hours=1)
            
            # Convertimos esa hora a string legible
            txt_hora_objetivo = hora_objetivo.strftime('%Y-%m-%d %H:%M')
            
            # --- MOSTRAR RESULTADOS ---
            col1, col2 = st.columns(2)
            
            with col1:
                direccion = "SUBIR (LONG) 🚀" if prediccion[0] == 1 else "BAJAR (SHORT) 🩸"
                color_bg = "rgba(0,255,0,0.2)" if prediccion[0] == 1 else "rgba(255,0,0,0.2)"
                
                st.markdown(f"""
                <div style='background-color: {color_bg}; padding: 20px; border-radius: 10px; text-align: center;'>
                    <h2 style='margin:0'>{direccion}</h2>
                    <p style='margin:0'>Confianza IA: <b>{confianza:.1%}</b></p>
                </div>
                """, unsafe_allow_html=True)
                
            with col2:
                st.info(f"""
                🎯 **Objetivo Temporal:**
                Esta predicción indica dónde cerrará la vela de las:
                
                **{txt_hora_objetivo}** (Hora del Gráfico/Servidor)
                
                *Nota: Compara esta hora con la última vela de tu gráfico.*
                """)

else:
    st.error("Error: No se cargaron datos. Revisa el archivo CSV en GitHub.")
        
