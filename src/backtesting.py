import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib

COLUMNAS_NO_FEATURES = ['timestamp', 'open', 'high', 'low', 'close', 'volume',
                         'close_futuro', 'umbral', 'variacion', 'target']
COMISION = 0.001  # 0.1% por operación (aproximado a Binance spot)

def preparar_X_y(df):
    features = [col for col in df.columns if col not in COLUMNAS_NO_FEATURES]
    return df[features], df['target'], features

def simular_estrategia(df, y_pred):
    df = df.copy().reset_index(drop=True)
    df['prediccion'] = y_pred

    # Retorno real de mercado en cada vela (close a close, para Buy & Hold)
    df['retorno_mercado'] = df['close'].pct_change().fillna(0)

    # La predicción de la vela t se calcula con datos hasta su cierre, así que la posición
    # solo puede tomarse a partir de ahí y captura el retorno de la vela siguiente (t -> t+1).
    # Simplificación: se mantiene 1 vela por señal, aunque el target mira 2 velas hacia delante.
    df['posicion'] = df['prediccion'].shift(1).fillna(0)
    df['retorno_estrategia'] = df['posicion'] * df['retorno_mercado']

    # Comisión al abrir (0 -> 1) y al cerrar (1 -> 0) la posición
    df['cambio_posicion'] = df['posicion'].diff().fillna(df['posicion'])
    df['comision_pagada'] = np.where(df['cambio_posicion'] != 0, COMISION, 0)

    # Retorno neto de la estrategia, restando comisiones
    df['retorno_neto'] = df['retorno_estrategia'] - df['comision_pagada']

    # Curvas de capital acumulado (partiendo de 1 = 100%)
    df['capital_estrategia'] = (1 + df['retorno_neto']).cumprod()
    df['capital_buy_hold'] = (1 + df['retorno_mercado']).cumprod()

    return df

def calcular_metricas(df, periodos_por_año=6*365):  # 6 velas de 4h al día x 365 días
    retorno_total_estrategia = df['capital_estrategia'].iloc[-1] - 1
    retorno_total_buy_hold = df['capital_buy_hold'].iloc[-1] - 1

    # Sharpe ratio: retorno medio / desviación estándar, anualizado
    media = df['retorno_neto'].mean()
    std = df['retorno_neto'].std()
    sharpe = (media / std) * np.sqrt(periodos_por_año) if std > 0 else 0

    # Máximo drawdown: mayor caída desde un máximo acumulado
    capital = df['capital_estrategia']
    maximo_acumulado = capital.cummax()
    drawdown = (capital - maximo_acumulado) / maximo_acumulado
    max_drawdown = drawdown.min()

    n_operaciones = (df['cambio_posicion'] == 1).sum()  # posiciones abiertas

    return {
        'retorno_total_estrategia_%': retorno_total_estrategia * 100,
        'retorno_total_buy_hold_%': retorno_total_buy_hold * 100,
        'sharpe_ratio': sharpe,
        'max_drawdown_%': max_drawdown * 100,
        'n_operaciones': n_operaciones,
        'comisiones_totales_%': df['comision_pagada'].sum() * 100,
    }

def graficar_resultados(df):
    plt.figure(figsize=(12, 6))
    plt.plot(df['timestamp'], df['capital_estrategia'], label='Estrategia (modelo)')
    plt.plot(df['timestamp'], df['capital_buy_hold'], label='Buy & Hold', alpha=0.7)
    plt.title('Evolución del capital: Estrategia vs Buy & Hold')
    plt.xlabel('Fecha')
    plt.ylabel('Capital (base 1.0)')
    plt.legend()
    plt.tight_layout()
    os.makedirs('reports', exist_ok=True)
    plt.savefig('reports/backtest_resultado.png')
    print("Gráfico guardado en reports/backtest_resultado.png")

if __name__ == '__main__':
    modelo = joblib.load('models/xgb_baseline.pkl')
    test = pd.read_csv('data/processed/test.csv', parse_dates=['timestamp'])

    X_test, y_test, features = preparar_X_y(test)
    y_pred = modelo.predict(X_test)

    df_resultado = simular_estrategia(test, y_pred)
    metricas = calcular_metricas(df_resultado)

    print("\n" + "="*50)
    print("RESULTADOS DEL BACKTEST")
    print("="*50)
    for k, v in metricas.items():
        print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")

    graficar_resultados(df_resultado)

    df_resultado.to_csv('reports/backtest_detalle.csv', index=False)
    print("\nDetalle guardado en reports/backtest_detalle.csv")