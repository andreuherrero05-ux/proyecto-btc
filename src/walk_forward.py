import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os

COLUMNAS_NO_FEATURES = ['timestamp', 'open', 'high', 'low', 'close', 'volume',
                         'close_futuro', 'umbral', 'variacion', 'target']

def preparar_X_y(df):
    features = [col for col in df.columns if col not in COLUMNAS_NO_FEATURES]
    return df[features], df['target'], features

def entrenar_modelo(X_train, y_train):
    n_clase_0 = (y_train == 0).sum()
    n_clase_1 = (y_train == 1).sum()
    scale_pos_weight = n_clase_0 / n_clase_1

    modelo = xgb.XGBClassifier(
        n_estimators=80,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=2.0,
        min_child_weight=5,
        scale_pos_weight=scale_pos_weight,
        eval_metric='logloss',
        random_state=42
    )
    modelo.fit(X_train, y_train)
    return modelo

def walk_forward(path_target='data/processed/btc_4h_target.csv',
                  n_ventanas=6,
                  pct_train_inicial=0.5,
                  horizonte=2):
    df = pd.read_csv(path_target, parse_dates=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    n_total = len(df)
    n_train_inicial = int(n_total * pct_train_inicial)
    n_restante = n_total - n_train_inicial
    tamano_ventana_test = n_restante // n_ventanas

    resultados = []

    for i in range(n_ventanas):
        fin_train = n_train_inicial + (i * tamano_ventana_test)
        fin_test = fin_train + tamano_ventana_test

        # Se descartan las últimas `horizonte` filas de train: su target usa precios del test
        train = df.iloc[:fin_train - horizonte]
        test = df.iloc[fin_train:fin_test]

        if len(test) == 0:
            break

        X_train, y_train, features = preparar_X_y(train)
        X_test, y_test, _ = preparar_X_y(test)

        modelo = entrenar_modelo(X_train, y_train)
        y_pred = modelo.predict(X_test)

        # Baseline ingenuo: siempre predecir la clase mayoritaria del propio test
        baseline_acc = max(y_test.mean(), 1 - y_test.mean())

        resultado = {
            'ventana': i + 1,
            'train_desde': train['timestamp'].min(),
            'train_hasta': train['timestamp'].max(),
            'test_desde': test['timestamp'].min(),
            'test_hasta': test['timestamp'].max(),
            'n_train': len(train),
            'n_test': len(test),
            'accuracy': accuracy_score(y_test, y_pred),
            'baseline_accuracy': baseline_acc,
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
        }
        resultados.append(resultado)

        print(f"\nVentana {i+1}: test {test['timestamp'].min().date()} → {test['timestamp'].max().date()}")
        print(f"  Accuracy: {resultado['accuracy']:.3f}  |  Baseline: {resultado['baseline_accuracy']:.3f}  |  F1: {resultado['f1']:.3f}")

    return pd.DataFrame(resultados)

if __name__ == '__main__':
    df_resultados = walk_forward()

    print("\n" + "="*70)
    print("RESUMEN WALK-FORWARD")
    print("="*70)
    print(df_resultados[['ventana', 'test_desde', 'test_hasta', 'accuracy', 'baseline_accuracy', 'f1']])

    print(f"\nAccuracy media del modelo:   {df_resultados['accuracy'].mean():.3f}")
    print(f"Accuracy media del baseline: {df_resultados['baseline_accuracy'].mean():.3f}")
    print(f"F1 medio: {df_resultados['f1'].mean():.3f}")

    os.makedirs('reports', exist_ok=True)  
    df_resultados.to_csv('reports/walk_forward_resultados.csv', index=False)
    print("\nGuardado en reports/walk_forward_resultados.csv")