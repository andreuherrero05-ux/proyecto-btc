import pandas as pd
import pandas_ta as ta
import os

def calcular_features(path_processed='data/processed/btc_4h_clean.csv'):
    df = pd.read_csv(path_processed, parse_dates=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    # --- Tendencia: EMAs ---
    df['ema_9'] = ta.ema(df['close'], length=9)
    df['ema_21'] = ta.ema(df['close'], length=21)
    df['ema_50'] = ta.ema(df['close'], length=50)

    # Relación entre EMAs (en vez del valor absoluto, mejor la diferencia relativa)
    df['ema_9_21_diff'] = (df['ema_9'] - df['ema_21']) / df['ema_21']
    df['ema_21_50_diff'] = (df['ema_21'] - df['ema_50']) / df['ema_50']

    # --- Tendencia: MACD ---
    macd = ta.macd(df['close'], fast=12, slow=26, signal=9)
    df['macd'] = macd['MACD_12_26_9']
    df['macd_signal'] = macd['MACDs_12_26_9']
    df['macd_diff'] = df['macd'] - df['macd_signal']

    # --- Momentum: RSI ---
    df['rsi_14'] = ta.rsi(df['close'], length=14)

    # --- Volatilidad: ATR ---
    df['atr_14'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    # Normalizado respecto al precio, para que sea comparable entre distintas épocas de precio
    df['atr_14_pct'] = df['atr_14'] / df['close']

    # --- Volumen: volumen relativo respecto a su media móvil de 20 velas ---
    df['vol_sma_20'] = df['volume'].rolling(window=20).mean()
    df['vol_relativo'] = df['volume'] / df['vol_sma_20']

    # Las primeras filas van a tener NaN 
    n_antes = len(df)
    df = df.dropna().reset_index(drop=True)
    n_despues = len(df)
    print(f"Filas eliminadas por NaN inicial (warm-up de indicadores): {n_antes - n_despues}")

    return df

if __name__ == '__main__':
    os.makedirs('data/processed', exist_ok=True)
    df_features = calcular_features()
    df_features.to_csv('data/processed/btc_4h_features.csv', index=False)
    print(f"Guardado en data/processed/btc_4h_features.csv")
    print(df_features.shape)
    print(df_features.columns.tolist())
    