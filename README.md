# Predicción de movimientos de Bitcoin en velas de 4h

Clasificador con XGBoost que intenta predecir si el precio de BTC/USDT subirá más de un umbral en las próximas 8 horas (2 velas de 4h), evaluado con validación walk-forward y un backtest con comisiones.

**Resultado:** con indicadores técnicos clásicos no he encontrado señal explotable. El modelo no supera a un clasificador que siempre predice la clase mayoritaria en ninguna de las 6 ventanas de validación, y la estrategia pierde dinero frente a Buy & Hold.

## Datos

- Velas OHLCV de 4h de BTC/USDT en Binance desde enero de 2019, descargadas con [ccxt](https://github.com/ccxt/ccxt) (unas 17.400 velas).
- Faltan 5 velas en total, todas en 2019-2020. No las he rellenado.
- Los datos no están en el repositorio; se generan con los scripts.

## Metodología

**Features:** EMAs de 9, 21 y 50 (como diferencias relativas entre ellas), MACD, RSI 14, ATR 14 (también normalizado por el precio) y volumen relativo a su media de 20 velas.

**Target:** 1 si el cierre dentro de 2 velas supera al actual en más de `0.2 × ATR`, 0 en otro caso. Uso un umbral basado en el ATR en lugar de un porcentaje fijo porque la volatilidad de BTC cambia mucho entre épocas. El multiplicador 0.2 deja las clases en 38/62 (ver `src/explorar_umbral.py`).

**Validación:**
- Split temporal 80/20 (train 2019-01 → 2025-05, test 2025-05 → 2026-12).
- Walk-forward con ventana expansiva: 6 ventanas de test entre 2022-12 y 2026-12.
- En ambos casos quito las 2 últimas filas de train antes de cada test, porque su target usa precios del periodo de test.

**Modelo:** XGBoost poco profundo y regularizado (`max_depth=3`, 80 árboles, L1/L2), con `scale_pos_weight` para el desbalance de clases.

## Resultados

### Walk-forward

| Ventana | Periodo de test | Accuracy modelo | Accuracy baseline | F1 |
|---|---|---|---|---|
| 1 | 2022-12 → 2023-08 | 0.507 | 0.645 | 0.387 |
| 2 | 2023-08 → 2024-04 | 0.598 | 0.619 | 0.287 |
| 3 | 2024-04 → 2024-12 | 0.558 | 0.600 | 0.393 |
| 4 | 2024-12 → 2025-08 | 0.498 | 0.604 | 0.532 |
| 5 | 2025-08 → 2026-04 | 0.521 | 0.630 | 0.477 |
| 6 | 2026-04 → 2026-12 | 0.489 | 0.613 | 0.486 |
| **Media** | | **0.528** | **0.619** | **0.427** |

El baseline siempre predice la clase mayoritaria del periodo de test.

### Backtest (test 2025-05 → 2026-12)

Estrategia long-only: si el modelo predice "sube" al cierre de una vela, se compra y se mantiene durante la vela siguiente. Comisión del 0,1 % al abrir y al cerrar.

| Métrica | Estrategia | Buy & Hold |
|---|---|---|
| Retorno total | -62,6 % | -53,3 % |
| Sharpe anualizado | -1,79 | |
| Máximo drawdown | -66,0 % | |
| Operaciones | 344 | |
| Comisiones acumuladas | 68,8 % | |

![Capital de la estrategia frente a Buy & Hold](reports/backtest_resultado.png)

El periodo de test coincide con una caída fuerte de BTC (de unos 104.800 a 48.900 USDT). Sin comisiones la estrategia habría perdido un 25,6 %, menos que Buy & Hold, pero solo porque estaba fuera del mercado más de la mitad del tiempo (dentro un 42 %), no porque acertara más. Con comisiones pierde más que Buy & Hold: con una señal tan débil, el coste de entrar y salir 344 veces se come cualquier ventaja.

## Limitaciones

- Los hiperparámetros los ajusté mirando el conjunto de test, así que los resultados en test son algo optimistas (aunque aun así salen negativos).
- El backtest mantiene cada posición 1 vela, mientras que el target mira 2 velas hacia delante.
- No modela slippage ni el spread, solo la comisión.
- El resultado es inestable: quitar 2 filas de train para eliminar la fuga cambió el retorno del backtest varios puntos.

## Próximos pasos

- Añadir el funding rate de los futuros perpetuos como feature. La descarga ya está hecha (`src/data_download_derivates.py`), falta integrarlo en el pipeline.
- Separar un conjunto de validación para elegir hiperparámetros.
- Filtrar señales por probabilidad para operar menos.

## Cómo ejecutarlo

Requiere Python 3.12 o superior.

```
pip install -r requirements.txt
```

Desde la raíz del proyecto, en este orden:

```
python src/data_download.py      # descarga velas de Binance
python src/preprocessing.py      # limpieza y comprobación de huecos
python src/features.py           # indicadores técnicos
python src/target.py             # target
python src/split.py              # split temporal train/test
python src/model.py              # entrenamiento
python src/backtesting.py        # backtest
python src/walk_forward.py       # validación walk-forward
```

## Estructura

```
src/
  data_download.py              descarga de velas OHLCV
  data_download_derivates.py    descarga del funding rate (aún no se usa)
  preprocessing.py              limpieza
  features.py                   indicadores técnicos
  target.py                     definición del target
  explorar_umbral.py            balance de clases según el multiplicador del ATR
  split.py                      split temporal
  model.py                      entrenamiento y evaluación
  backtesting.py                simulación de la estrategia
  walk_forward.py               validación walk-forward
reports/                        gráficos y resultados
```

El proyecto es educativo y no es una recomendación de inversión.
