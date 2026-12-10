import pandas as pd
import xgboost as xgb
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)
import matplotlib.pyplot as plt
import os
import joblib

# Columnas que NO son features (identificadores, precios crudos, columnas auxiliares del target)
COLUMNAS_NO_FEATURES = ['timestamp', 'open', 'high', 'low', 'close', 'volume',
                         'close_futuro', 'umbral', 'variacion', 'target']

def cargar_datos():
    train = pd.read_csv('data/processed/train.csv', parse_dates=['timestamp'])
    test = pd.read_csv('data/processed/test.csv', parse_dates=['timestamp'])
    return train, test

def preparar_X_y(df):
    features = [col for col in df.columns if col not in COLUMNAS_NO_FEATURES]
    X = df[features]
    y = df['target']
    return X, y, features

def entrenar_modelo(X_train, y_train):
    n_clase_0 = (y_train == 0).sum()
    n_clase_1 = (y_train == 1).sum()
    scale_pos_weight = n_clase_0 / n_clase_1
    print(f"scale_pos_weight calculado: {scale_pos_weight:.2f}")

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

def evaluar_modelo(modelo, X, y, nombre_conjunto=''):
    y_pred = modelo.predict(X)

    print(f"\n{'='*50}")
    print(f"Evaluación en {nombre_conjunto}")
    print(f"{'='*50}")
    print(f"Accuracy:  {accuracy_score(y, y_pred):.3f}")
    print(f"Precision: {precision_score(y, y_pred):.3f}")
    print(f"Recall:    {recall_score(y, y_pred):.3f}")
    print(f"F1-score:  {f1_score(y, y_pred):.3f}")
    print(f"\nMatriz de confusión:")
    print(confusion_matrix(y, y_pred))
    print(f"\nReporte completo:")
    print(classification_report(y, y_pred, target_names=['No sube', 'Sube']))

    return y_pred

def graficar_feature_importance(modelo, features):
    importancias = modelo.feature_importances_
    df_imp = pd.DataFrame({'feature': features, 'importancia': importancias})
    df_imp = df_imp.sort_values('importancia', ascending=True)

    plt.figure(figsize=(10, 6))
    plt.barh(df_imp['feature'], df_imp['importancia'])
    plt.title('Feature Importance - XGBoost')
    plt.xlabel('Importancia')
    plt.tight_layout()
    os.makedirs('reports', exist_ok=True)
    plt.savefig('reports/feature_importance.png')
    print("\nGráfico guardado en reports/feature_importance.png")

if __name__ == '__main__':
    train, test = cargar_datos()

    X_train, y_train, features = preparar_X_y(train)
    X_test, y_test, _ = preparar_X_y(test)

    print(f"Features usadas ({len(features)}): {features}")

    modelo = entrenar_modelo(X_train, y_train)

    # Evaluación en ambos conjuntos: comparar train vs test es clave para detectar overfitting
    evaluar_modelo(modelo, X_train, y_train, nombre_conjunto='TRAIN')
    evaluar_modelo(modelo, X_test, y_test, nombre_conjunto='TEST')

    graficar_feature_importance(modelo, features)

    os.makedirs('models', exist_ok=True)
    joblib.dump(modelo, 'models/xgb_baseline.pkl')
    print("\nModelo guardado en models/xgb_baseline.pkl")