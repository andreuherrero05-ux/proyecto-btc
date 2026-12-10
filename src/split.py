import pandas as pd
import os

def train_test_split_temporal(path_target='data/processed/btc_4h_target.csv',
                                pct_train=0.8,
                                horizonte=2):
    df = pd.read_csv(path_target, parse_dates=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    n_train = int(len(df) * pct_train)

    # El target de las últimas `horizonte` filas de train se calcula con precios que ya
    # caen en test, así que se descartan para evitar fuga de información
    train = df.iloc[:n_train - horizonte].copy()
    test = df.iloc[n_train:].copy()

    print(f"Train: {len(train)} filas | {train['timestamp'].min()} → {train['timestamp'].max()}")
    print(f"Test:  {len(test)} filas | {test['timestamp'].min()} → {test['timestamp'].max()}")

    print(f"\nBalance de clases en train: {train['target'].mean()*100:.1f}% clase 1")
    print(f"Balance de clases en test:  {test['target'].mean()*100:.1f}% clase 1")

    return train, test

if __name__ == '__main__':
    train, test = train_test_split_temporal()
    train.to_csv('data/processed/train.csv', index=False)
    test.to_csv('data/processed/test.csv', index=False)
    print("\nGuardado train.csv y test.csv en data/processed/")
    