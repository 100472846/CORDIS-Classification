"""Predecir categorías en proyectos nuevos a partir de un CSV."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from common import features

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='rl',choices=['rl','svm_l2','svm_l1','metadata','combined'])
    p.add_argument('--models-dir',default='models')
    p.add_argument('--input',required=True,help='CSV con summary y, si procede, metadatos')
    p.add_argument('--output',default='predicciones.csv')
    a=p.parse_args()
    df=pd.read_csv(a.input)
    bundle=joblib.load(Path(a.models_dir)/f'{a.model}.joblib')
    pred=bundle['model'].predict(features(df,bundle))
    result=pd.DataFrame({'predicted_label':pred})
    if 'projectID' in df.columns:
        result.insert(0,'projectID',df['projectID'].to_numpy())
    result.to_csv(a.output,index=False)
    print(f'Predicciones guardadas en {a.output} ({len(result)} registros)')

if __name__=='__main__':
    main()
