import ccxt
import pandas as pd
import time
import os


def descargar_funding(symbol='BTC/USDT:USDT', desde='2019-01-01T00:00:00Z', limite=1000):
    """Descarga todo el histórico de funding rate del perpetuo BTC/USDT en Binance.

    Se hace paginación manual (backfill), igual que con las velas:
    pedimos un bloque, avanzamos el puntero temporal y repetimos hasta llegar al presente.
    """
    exchange = ccxt.binanceusdm()
    since = exchange.parse8601(desde)
    registros = []

    while True:
        bloque = exchange.fetch_funding_rate_history(symbol, since=since, limit=limite)
        if not bloque:
            break
        registros += bloque
        since = bloque[-1]['timestamp'] + 1  # continuar justo después del último registro
        time.sleep(exchange.rateLimit / 1000)  # respetar límites de la API
        if len(bloque) < limite:
            break  

    if not registros:
        raise RuntimeError('La API no devolvió ningún registro de funding rate.')

    df = pd.DataFrame([
        {'timestamp': r['timestamp'], 'funding_rate': r['fundingRate']}
        for r in registros
    ])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = (df.drop_duplicates(subset='timestamp')
            .sort_values('timestamp')
            .reset_index(drop=True))
    return df


if __name__ == '__main__':
    os.makedirs('data/raw', exist_ok=True)
    df = descargar_funding()
    df.to_csv('data/raw/btc_funding_raw.csv', index=False)

    print(f"Descargados {df.shape[0]} registros de funding rate. Guardado en data/raw/btc_funding_raw.csv")
    print(f"Primer registro: {df['timestamp'].min()}")
    print(f"Último registro: {df['timestamp'].max()}")

    # Comprobación: el funding de BTCUSDT se liquida cada 8h, así que esperamos ~3 registros al día
    separacion = df['timestamp'].diff().dropna()
    print(f"Separación mediana entre registros: {separacion.median()}")
    print(f"Separación máxima entre registros:  {separacion.max()}")
    print("\nPrimeras filas:")
    print(df.head())
    print("\nEstadísticas del funding rate:")
    print(df['funding_rate'].describe())