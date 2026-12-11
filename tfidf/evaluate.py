"""Evaluar sobre el test local sin volver a entrenar."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import features, label_l1

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', default='data')
    p.add_argument('--models-dir', default='models')
    p.add_argument('--output-dir', default='results/reproduced')
    p.add_argument('--model', default='all', choices=['all', 'rl','svm_l2','svm_l1','metadata','combined'])
    a = p.parse_args()
    df = pd.read_csv(Path(a.data_dir)/'test.csv')
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    paths = sorted(Path(a.models_dir).glob('*.joblib')) if a.model == 'all' else [Path(a.models_dir)/f'{a.model}.joblib']
    if not paths:
        raise FileNotFoundError('No se encontraron modelos. Ejecuta train.py primero.')
    summary = []
    for path in paths:
        bundle = joblib.load(path)
        name = bundle['name']; model = bundle['model']
        y = label_l1(df) if name == 'svm_l1' else df['label_l2_code'].to_numpy()
        pred = model.predict(features(df, bundle))
        result = {'modelo': name, 'accuracy': accuracy_score(y,pred), 'macro_f1': f1_score(y,pred,average='macro',zero_division=0), 'weighted_f1': f1_score(y,pred,average='weighted',zero_division=0)}
        summary.append(result)
        print(result)
        d = out/name; d.mkdir(parents=True,exist_ok=True)
        pd.DataFrame({'projectID': df['projectID'], 'y_true': y, 'y_pred': pred}).to_csv(d/'predicciones_test.csv',index=False)
        pd.DataFrame(classification_report(y,pred,output_dict=True,zero_division=0)).T.to_csv(d/'metricas_por_clase.csv')
        fig, ax = plt.subplots(figsize=(11,9))
        ConfusionMatrixDisplay.from_predictions(y,pred,normalize='true',ax=ax,cmap='Blues',xticks_rotation=90,include_values=(name=='svm_l1'))
        fig.tight_layout(); fig.savefig(d/'matriz_confusion.png',dpi=150); plt.close(fig)
    pd.DataFrame(summary).to_csv(out/'metricas_test.csv',index=False)

if __name__ == '__main__':
    main()
