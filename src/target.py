import pandas as pd
import os

def calcular_target(path_features='data/processed/btc_4h_features.csv',
                     horizonte=2,          
                     multiplicador_atr=0.2 
                     ):
    df = pd.read_csv(path_features, parse_dates=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    # Precio futuro: el close dentro de `horizonte` velas
    df['close_futuro'] = df['close'].shift(-horizonte)

    # Umbral dinámico: una fracción del ATR actual, en términos absolutos de precio
    df['umbral'] = df['atr_14'] * multiplicador_atr

    # Variación absoluta de precio hasta el horizonte
    df['variacion'] = df['close_futuro'] - df['close']

    # Target: 1 si sube más que el umbral, 0 en caso contrario (incluye bajadas y movimientos laterales)
    df['target'] = (df['variacion'] > df['umbral']).astype(int)

    # Las últimas `horizonte` filas no tienen close_futuro (no hay datos suficientes hacia adelante)
    n_antes = len(df)
    df = df.dropna(subset=['close_futuro']).reset_index(drop=True)
    n_despues = len(df)
    print(f"Filas eliminadas (sin horizonte futuro suficiente): {n_antes - n_despues}")

    # Comprobación de balance de clases
    balance = df['target'].value_counts(normalize=True) * 100
    print("\nBalance de clases:")
    print(balance)

    return df

if __name__ == '__main__':
    os.makedirs('data/processed', exist_ok=True)
    df_target = calcular_target()
    df_target.to_csv('data/processed/btc_4h_target.csv', index=False)
    print(f"\nGuardado en data/processed/btc_4h_target.csv")
    print(df_target.shape)
