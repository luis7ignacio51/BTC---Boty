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
st.set_page_config(page_title="Crypto Sniper Universal", layout="wide", page_icon="🚀")
st.title("🚀 Crypto Sniper Universal (Sistema Híbrido Automático)")

tz_bolivia = pytz.timezone('America/La_Paz')

# --- SELECTOR DE ACTIVO ---
st.sidebar.header("🎯 Configuración")
activos = {
    "Bitcoin (BTC)": "BTC-USD",
    "Ethereum (ETH)": "ETH-USD",
    "Solana (SOL)": "SOL-USD",
    "Ripple (XRP)": "XRP-USD",
    "Dogecoin (DOGE)": "DOGE-USD",
    "Cardano (ADA)": "ADA-USD",
    "Chainlink (LINK)": "LINK-USD"
}

seleccion = st.sidebar.selectbox("Selecciona Criptomoneda:", list(activos.keys()))
ticker_actual = activos[seleccion]

# --- 1. MOTOR DE DATOS UNIVERSAL (DETECTA CSVs AUTOMÁTICAMENTE) ---
@st.cache_data(ttl=300) 
def cargar_datos(ticker):
    df_final = pd.DataFrame()
    
    # A. INTENTAR CARGAR CSV HISTÓRICO
    # El sistema busca un archivo con el nombre EXACTO del ticker (ej: "SOL-USD.csv")
    nombre_archivo = f"{ticker}.csv"
    
    # Caso especial para tu archivo de Bitcoin que tiene nombre único
    if ticker == "BTC-USD": 
        # Intentamos primero con tu nombre personalizado
        try:
            df_hist = pd.read_csv("BTCUSD_1h_Combined_Index.csv")
            df_hist['Datetime'] = pd.to_datetime(df_hist['Open time'])
            df_hist.set_index('Datetime', inplace=True)
            df_hist = df_hist[['Open', 'High', 'Low', 'Close', 'Volume']]
            df_hist = df_hist[df_hist.index <= datetime.now()]
            df_final = df_hist
            st.toast(f"📂 Histórico de BTC cargado desde CSV especial", icon="💾")
        except:
            pass
    
    # Intento genérico para cualquier otra moneda (SOL, XRP, etc.)
    if df_final.empty:
        try:
            df_hist = pd.read_csv(nombre_archivo)
            
            # Detectar columna de fecha automáticamente (soporta 'Date', 'time', 'Open time')
            col_fecha = None
            for col in df_hist.columns:
                if 'date' in col.lower() or 'time' in col.lower():
                    col_fecha = col
                    break
            
            if col_fecha:
                df_hist['Datetime'] = pd.to_datetime(df_hist[col_fecha])
                df_hist.set_index('Datetime', inplace=True)
                
                # Normalizar nombres de columnas a mayúscula inicial (Open, Close...)
                df_hist.rename(columns=lambda x: x.capitalize(), inplace=True)
                
                # Asegurar columnas clave
                cols_req = ['Open', 'High', 'Low', 'Close']
                if all(c in df_hist.columns for c in cols_req):
                    df_final = df_hist[cols_req]
                    if 'Volume' in df_hist.columns:
                        df_final['Volume'] = df_hist['Volume']
                    st.toast(f"📂 Histórico de {ticker} cargado desde CSV", icon="💾")
        except:
            pass # Si no hay archivo, no pasa nada

    # B. DESCARGAR DATOS RECIENTES (YAHOO FINANCE)
    try:
        df_yahoo = yf.download(ticker, period="2y", interval="1h")
        
        if isinstance(df_yahoo.columns, pd.MultiIndex):
            df_yahoo.columns = df_yahoo.columns.get_level_values(0)
        df_yahoo.index = pd.to_datetime(df_yahoo.index).tz_localize(None)
        
        # C. FUSIÓN INTELIGENTE
        if not df_final.empty:
            # Combinamos histórico + reciente
            df_final = pd.concat([df_final, df_yahoo])
            # Eliminamos duplicados priorizando Yahoo (más fresco)
            df_final = df_final[~df_final.index.duplicated(keep='last')]
        else:
            df_final = df_yahoo
            
    except Exception:
        pass

    if not df_final.empty:
        df_final.sort_index(inplace=True)
        
    return df_final

# --- 2. INDICADORES TÉCNICOS ---
def procesar_indicadores(df):
    if df.empty: return df
    
    # Tendencia
    df['EMA_20'] = df.ta.ema(length=20)
    df['EMA_50'] = df.ta.ema(length=50)
    df['EMA_200'] = df.ta.ema(length=200)
    
    # MACD & ADX
    df.ta.macd(append=True)
    df.ta.adx(append=True)

    # Momentum
    df['RSI'] = df.ta.rsi(length=14)
    df.ta.stochrsi(append=True) 
    
    # Volumen
    if 'Volume' in df.columns:
        df['MFI'] = df.ta.mfi(length=14)
    else:
        df['MFI'] = 50

    # Volatilidad (Bandas Bollinger Manuales)
    sma_20 = df['Close'].rolling(window=20).mean()
    std_20 = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = sma_20 + (std_20 * 2)
    df['BB_Lower'] = sma_20 - (std_20 * 2)
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / sma_20
    df['ATR'] = df.ta.atr(length=14)

    # Contexto
    df['Hora'] = df.index.hour
    df['DiaSemana'] = df.index.dayofweek
    
    # Target
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    df.dropna(inplace=True)
    return df

# --- 3. INTERFAZ ---

if st.sidebar.button("🔄 Recargar Datos"):
    st.cache_data.clear()

with st.spinner(f'Buscando datos para {ticker_actual}...'):
    df_raw = cargar_datos(ticker_actual)

if not df_raw.empty:
    df = procesar_indicadores(df_raw)
    
    # Header
    ultimo = df['Close'].iloc[-1]
    cambio = df['Close'].iloc[-1] - df['Close'].iloc[-2]
    color = "green" if cambio > 0 else "red"
    
    c1, c2 = st.columns([3, 1])
    c1.markdown(f"### {seleccion}")
    c1.markdown(f"<h1 style='color:{color}'>${ultimo:,.4f}</h1>", unsafe_allow_html=True)
    
    # Info de fuente de datos
    origen_datos = "Yahoo (2 años)"
    if len(df) > 18000: # Si hay más de 18k velas (aprox 2 años), es que cargó CSV
        origen_datos = "Híbrido (CSV Histórico + Yahoo)"
        c2.success(f"Modo Experto Activado 🧠")
    else:
        c2.warning("Modo Básico (Solo Yahoo)")
        
    c2.caption(f"Fuente: {origen_datos}")
    c2.caption(f"Total Velas: {len(df):,}")

    # Gráfico
    st.subheader("Gráfico H1")
    df_ver = df.tail(100)
    fig = go.Figure(data=[go.Candlestick(x=df_ver.index, open=df_ver['Open'], high=df_ver['High'], low=df_ver['Low'], close=df_ver['Close'], name=ticker_actual)])
    fig.add_trace(go.Scatter(x=df_ver.index, y=df_ver['EMA_50'], line=dict(color='cyan', width=1), name="EMA 50"))
    fig.add_trace(go.Scatter(x=df_ver.index, y=df_ver['BB_Upper'], line=dict(color='gray', width=1, dash='dot'), name="Bollinger Sup"))
    fig.add_trace(go.Scatter(x=df_ver.index, y=df_ver['BB_Lower'], line=dict(color='gray', width=1, dash='dot'), name="Bollinger Inf"))
    fig.update_layout(template="plotly_dark", height=450, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

    # IA
    st.write("---")
    if st.button("🔮 Predecir Próxima Hora", type="primary"):
        with st.spinner("Procesando..."):
            # Features dinámicas
            cols_macd = [c for c in df.columns if "MACD" in c]
            cols_stoch = [c for c in df.columns if "STOCH" in c]
            cols_adx = [c for c in df.columns if "ADX" in c or "DMP" in c or "DMN" in c]
            features = ['RSI', 'MFI', 'EMA_20', 'EMA_50', 'BB_Width', 'ATR', 'Hora', 'Close'] + cols_macd + cols_stoch + cols_adx
            features = [f for f in features if f in df.columns]

            # Entrenar
            train = df.iloc[:-500]
            test = df.iloc[-500:]
            model = RandomForestClassifier(n_estimators=200, min_samples_split=50, random_state=42)
            model.fit(train[features], train["Target"])
            
            # Predecir
            precision = precision_score(test["Target"], model.predict(test[features]))
            ultimo_dato = df.iloc[-1:][features]
            prediccion = model.predict(ultimo_dato)[0]
            confianza = max(model.predict_proba(ultimo_dato)[0])
            hora_cierre = (df.index[-1] + timedelta(hours=1)).strftime('%H:%M')

            # Resultados
            c_res1, c_res2, c_res3 = st.columns(3)
            c_res1.metric("Precisión Histórica", f"{precision:.1%}")
            
            direccion = "ALCISTA (SUBIR) 🚀" if prediccion == 1 else "BAJISTA (BAJAR) 📉"
            color_res = "green" if prediccion == 1 else "red"
            c_res2.markdown(f"<h3 style='color:{color_res}'>{direccion}</h3>", unsafe_allow_html=True)
            c_res2.write(f"Válido para cierre: **{hora_cierre}**")
            
            c_res3.metric("Confianza", f"{confianza:.1%}")

            # Importancia
            st.write("---")
            st.caption("Factores clave detectados:")
            importances = pd.DataFrame({'Indicador': features, 'Importancia': model.feature_importances_}).sort_values(by='Importancia', ascending=True).tail(10)
            fig_imp = go.Figure(go.Bar(x=importances['Importancia'], y=importances['Indicador'], orientation='h', marker=dict(color='#8884d8')))
            fig_imp.update_layout(height=300, margin=dict(l=0,r=0,t=0,b=0))
            st.plotly_chart(fig_imp, use_container_width=True)

else:
    st.error("No se pudieron cargar datos. Intenta más tarde.")
    
