"""Entrenar modelos CORDIS desde CSV locales. Ejemplo: python train.py --model all --data-dir data"""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score
from common import clean_texts, make_tfidf, add_metadata, make_meta_preprocessor, NUMERIC, CATEGORICAL, label_l1

OPTIONS = ['rl', 'svm_l2', 'svm_l1', 'metadata', 'combined']

def run(name, train, val, out):
    train_y = label_l1(train) if name == 'svm_l1' else train['label_l2_code'].to_numpy()
    val_y = label_l1(val) if name == 'svm_l1' else val['label_l2_code'].to_numpy()
    bundle = {'name': name}
    Xtr_text = Xva_text = Xtr_meta = Xva_meta = None
    if name != 'metadata':
        vec = make_tfidf()
        Xtr_text = vec.fit_transform(clean_texts(train['summary']))
        Xva_text = vec.transform(clean_texts(val['summary']))
        bundle['vectorizer'] = vec
        print(f'{name}: vocabulario TF-IDF = {Xtr_text.shape[1]}')
    if name in ('metadata', 'combined'):
        proc = make_meta_preprocessor()
        dtr, dva = add_metadata(train), add_metadata(val)
        Xtr_meta = proc.fit_transform(dtr[NUMERIC + CATEGORICAL])
        Xva_meta = proc.transform(dva[NUMERIC + CATEGORICAL])
        bundle['preprocessor'] = proc
    if name == 'combined':
        Xtr = hstack([Xtr_text, csr_matrix(Xtr_meta)], format='csr')
        Xva = hstack([Xva_text, csr_matrix(Xva_meta)], format='csr')
    elif name == 'metadata':
        Xtr, Xva = Xtr_meta, Xva_meta
    else:
        Xtr, Xva = Xtr_text, Xva_text

    if name == 'rl':
        model = LogisticRegression(C=5, max_iter=2000, random_state=42)
    elif name in ('svm_l2', 'svm_l1'):
        model = LinearSVC(C=1, max_iter=5000, random_state=42)
    elif name == 'metadata':
        model = LogisticRegression(C=1, max_iter=2000, random_state=42)
    else:
        model = LogisticRegression(C=5, solver='saga', max_iter=500, tol=1e-3, random_state=42)

    model.fit(Xtr, train_y)
    preds = model.predict(Xva)
    metrics = {'modelo': name, 'accuracy_val': accuracy_score(val_y, preds), 'macro_f1_val': f1_score(val_y, preds, average='macro', zero_division=0)}
    print(metrics)
    bundle['model'] = model
    joblib.dump(bundle, out / f'{name}.joblib')
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', default='data')
    p.add_argument('--output-dir', default='models')
    p.add_argument('--model', choices=['all'] + OPTIONS, default='all')
    a = p.parse_args()
    data = Path(a.data_dir)
    train = pd.read_csv(data / 'train.csv')
    val = pd.read_csv(data / 'validation.csv')
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    print(f'Train: {len(train)}, validación: {len(val)}')
    names = OPTIONS if a.model == 'all' else [a.model]
    rows = [run(name, train, val, out) for name in names]
    pd.DataFrame(rows).to_csv(out / 'metricas_validacion.csv', index=False)

if __name__ == '__main__':
    main()
