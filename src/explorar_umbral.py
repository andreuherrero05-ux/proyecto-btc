import pandas as pd

# Exploración del multiplicador de ATR para el umbral del target:
# muestra el balance de clases que sale con cada valor 

if __name__ == '__main__':
    df = pd.read_csv('data/processed/btc_4h_features.csv', parse_dates=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    horizonte = 2
    df['close_futuro'] = df['close'].shift(-horizonte)
    df['variacion'] = df['close_futuro'] - df['close']
    df = df.dropna(subset=['close_futuro'])

    for mult in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]:
        umbral = df['atr_14'] * mult
        target = (df['variacion'] > umbral).astype(int)
        pct_clase1 = target.mean() * 100
        print(f"multiplicador={mult}  →  clase 1: {pct_clase1:.1f}%  |  clase 0: {100-pct_clase1:.1f}%")
