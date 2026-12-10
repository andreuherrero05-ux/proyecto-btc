import pandas as pd
import os


def cargar_y_limpiar(path_raw='data/raw/btc_4h_raw.csv'):
    df = pd.read_csv(path_raw, parse_dates=['timestamp'])

    # Duplicados
    n_dup = df.duplicated(subset='timestamp').sum()
    df = df.drop_duplicates(subset='timestamp').reset_index(drop=True)

    # Huecos temporales
    df['diff'] = df['timestamp'].diff()
    huecos = df[df['diff'] != pd.Timedelta(hours=4)]

    # Valores anómalos
    anomalos = df[(df['high'] < df['low']) | (df['volume'] == 0)]

    print(f"Duplicados eliminados: {n_dup}")
    print(f"Huecos temporales detectados: {len(huecos) - 1}")  # -1 porque la primera fila siempre da NaT/diferente
    print(f"Filas con valores anómalos: {len(anomalos)}")

    df = df.drop(columns=['diff'])
    return df

if __name__ == '__main__':
    os.makedirs('data/processed', exist_ok=True)
    df_limpio = cargar_y_limpiar()
    df_limpio.to_csv('data/processed/btc_4h_clean.csv', index=False)
    print(f"Guardado en data/processed/btc_4h_clean.csv")
