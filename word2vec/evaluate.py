import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from sklearn.metrics import accuracy_score, f1_score
from sklearn.dummy import DummyClassifier
from predict import BASE, MODELS, RESULTS, document_vector, load_mlp


def predict_mlp(X, level, models_dir=MODELS):
    model, encoder = load_mlp(level, models_dir)
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(X), 256):
            batch = torch.tensor(X[start:start + 256], dtype=torch.float32)
            predictions.extend(model(batch).argmax(dim=1).numpy())
    return encoder.inverse_transform(predictions)


def metrics(name, y_true, y_pred, classes):
    return {
        'Modelo': name,
        'Macro-F1': f1_score(y_true, y_pred, labels=classes, average='macro', zero_division=0),
        'Accuracy': accuracy_score(y_true, y_pred),
        'Aciertos': int(np.sum(y_true == y_pred)),
        'Errores': int(np.sum(y_true != y_pred))
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate CORDIS Word2Vec classifiers')
    parser.add_argument('--test', default=str(BASE.parent / 'data' / 'test.csv'))
    parser.add_argument('--train', default=str(BASE.parent / 'data' / 'train.csv'))
    parser.add_argument('--retrained', action='store_true', help='Evaluate locally retrained models')
    args = parser.parse_args()
    models_dir = BASE / 'models_retrained' if args.retrained else MODELS
    print('Model source:', models_dir.name)
    print('Loading test dataset...')
    df = pd.read_csv(args.test)
    y_l2 = df['label_l2'].to_numpy()
    print('Test documents:', len(df))
    print('Loading Word2Vec and scaler...')
    w2v = Word2Vec.load(str(models_dir / 'word2vec.model'))
    scaler = joblib.load(models_dir / 'scaler_w2v.pkl')
    print('Generating document vectors...')
    tokens = [simple_preprocess(text) for text in df['summary'].fillna('')]
    X = np.array([document_vector(t, w2v) for t in tokens])
    X = scaler.transform(X)
    print('Feature matrix:', X.shape)
    hierarchy = pd.read_csv(RESULTS / 'jerarquia_EuroSciVoc.csv')
    mapping = dict(zip(hierarchy['label_l2'], hierarchy['label_l1']))
    y_l1 = np.array([mapping[label] for label in y_l2])
    classes_l2 = joblib.load(models_dir / 'label_encoder_mlp_optimizada.pkl').classes_
    classes_l1 = joblib.load(models_dir / 'label_encoder_L1.pkl').classes_
    print('Evaluating logistic regression...')
    lr = joblib.load(models_dir / 'clasificador_word2vec.pkl')
    pred_lr = lr.predict(X)
    print('Evaluating MLP L2...')
    pred_mlp = predict_mlp(X, 'l2', models_dir)
    print('Evaluating MLP L1...')
    pred_l1 = predict_mlp(X, 'l1', models_dir)
    pred_grouped = np.array([mapping[label] for label in pred_mlp])
    results = [
        metrics('LR L2', y_l2, pred_lr, classes_l2),
        metrics('MLP L2', y_l2, pred_mlp, classes_l2),
        metrics('MLP L2 agrupada', y_l1, pred_grouped, classes_l1),
        metrics('MLP L1 directa', y_l1, pred_l1, classes_l1)
    ]
    if Path(args.train).is_file():
        train = pd.read_csv(args.train)
        train_l2 = train['label_l2'].to_numpy()
        train_l1 = np.array([mapping[label] for label in train_l2])
        for name, y_train, y_test, classes in [
            ('Baseline L2', train_l2, y_l2, classes_l2),
            ('Baseline L1', train_l1, y_l1, classes_l1)
        ]:
            dummy = DummyClassifier(strategy='most_frequent')
            dummy.fit(np.zeros((len(y_train), 1)), y_train)
            pred = dummy.predict(np.zeros((len(y_test), 1)))
            results.append(metrics(name, y_test, pred, classes))
    else:
        print('Training CSV not available. Majority baselines skipped.')
    results = pd.DataFrame(results)
    print('\nFINAL EVALUATION')
    print('-' * 70)
    print(results.round(6).to_string(index=False))
    output = RESULTS / ('evaluacion_retrained.csv' if args.retrained else 'evaluacion_local.csv')
    results.to_csv(output, index=False)
    print('\nResults saved to:', output)


if __name__ == '__main__':
    main()
