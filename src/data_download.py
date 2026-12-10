import ccxt
import pandas as pd
import time
import os

def descargar_velas(symbol='BTC/USDT', timeframe='4h', desde='2019-01-01T00:00:00Z', limite=1000):
    exchange = ccxt.binance()
    since = exchange.parse8601(desde)
    todas_las_velas = []

    while True:
        velas = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limite)
        if not velas:
            break
        todas_las_velas += velas
        since = velas[-1][0] + 1 
        time.sleep(exchange.rateLimit / 1000)  # respetar límites de la API para no ser bloqueados
        if len(velas) < limite:
            break  

    df = pd.DataFrame(todas_las_velas, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    return df

if __name__ == '__main__':
    os.makedirs('data/raw', exist_ok=True)
    df = descargar_velas()
    df.to_csv('data/raw/btc_4h_raw.csv', index=False)
    print(f"Descargadas {df.shape[0]} velas. Guardado en data/raw/btc_4h_raw.csv")
    
    