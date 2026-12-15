"""Utilidades para reproducir los experimentos TF-IDF de CORDIS."""
import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
import nltk

L1_CODES = {
    'Medical and health sciences': [33, 35, 37, 39, 41],
    'Natural sciences': [43, 45, 47, 49, 51, 53],
    'Engineering and technology': [57, 59, 61, 63, 65, 67, 69, 71, 73, 75, 77],
    'Agricultural sciences': [79, 81, 83, 87],
    'Social sciences': [89, 91, 93, 97, 99, 101, 103, 105],
    'Humanities': [107, 109, 111, 113, 115],
}
CODE_TO_L1 = {x: k for k, xs in L1_CODES.items() for x in xs}
NUMERIC = ['totalCost', 'ecMaxContribution', 'duration_days', 'num_countries']
CATEGORICAL = ['coordinatorCountry']
PATTERN = re.compile(r'(?<!\S)([A-Za-z]{2})\|[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?')


def clean_texts(series):
    try:
        sw = set(stopwords.words('english'))
    except LookupError:
        nltk.download('stopwords', quiet=True)
        sw = set(stopwords.words('english'))
    stemmer = SnowballStemmer('english')
    def clean(value):
        tokens = re.findall(r'[a-zA-Z]+', str(value).lower())
        return ' '.join(stemmer.stem(t) for t in tokens if t not in sw and len(t) > 2)
    return [clean(t) for t in series.fillna('')]


def make_tfidf():
    return TfidfVectorizer(min_df=5, max_df=0.5, ngram_range=(1, 1), sublinear_tf=True)


def add_metadata(df):
    result = df.copy()
    start = pd.to_datetime(result['startDate'], errors='coerce')
    end = pd.to_datetime(result['endDate'], errors='coerce')
    result['duration_days'] = (end - start).dt.days
    def count(value):
        if pd.isna(value):
            return np.nan
        codes = PATTERN.findall(str(value))
        return len(set(x.upper() for x in codes)) if codes else np.nan
    result['num_countries'] = result['countryContr'].map(count)
    return result


def make_meta_preprocessor():
    return ColumnTransformer([
        ('numericas', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        ]), NUMERIC),
        ('categoricas', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore')),
        ]), CATEGORICAL),
    ])


def label_l1(df):
    y = df['label_l2_code'].map(CODE_TO_L1)
    if y.isna().any():
        codes = df.loc[y.isna(), 'label_l2_code'].unique().tolist()
        raise ValueError(f'Códigos L2 sin mapeo L1: {codes}. Revisar SciVocCodes.xlsx.')
    return y.to_numpy()


def features(df, bundle):
    name = bundle['name']
    text = None
    meta = None
    if name in ('rl', 'svm_l2', 'svm_l1', 'combined'):
        text = bundle['vectorizer'].transform(clean_texts(df['summary']))
    if name in ('metadata', 'combined'):
        md = add_metadata(df)
        meta = bundle['preprocessor'].transform(md[NUMERIC + CATEGORICAL])
    if name == 'combined':
        return hstack([text, csr_matrix(meta)], format='csr')
    if name == 'metadata':
        return meta
    return text
