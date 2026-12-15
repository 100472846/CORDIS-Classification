import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess

BASE = Path(__file__).resolve().parent
MODELS = BASE / 'models'
RESULTS = BASE / 'results'


class Word2VecMLP(nn.Module):
    def __init__(self, input_dim, num_classes, hidden1, hidden2, dropout):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def document_vector(tokens, model):
    vectors = [model.wv[word] for word in tokens if word in model.wv]
    return np.mean(vectors, axis=0) if vectors else np.zeros(model.vector_size)


def load_mlp(level, models_dir=MODELS):
    models_dir = Path(models_dir)
    if level == 'l1':
        filename = 'mlp_L1.pth'
        encoder_file = 'label_encoder_L1.pkl'
    else:
        filename = 'mlp_optimizada.pth'
        encoder_file = 'label_encoder_mlp_optimizada.pkl'
    checkpoint = torch.load(models_dir / filename, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if level == 'l1':
        model = nn.Sequential(
            nn.Linear(config['input_dim'], config['hidden1']), nn.ReLU(),
            nn.Linear(config['hidden1'], config['hidden2']), nn.ReLU(),
            nn.Linear(config['hidden2'], config['num_classes'])
        )
    else:
        model = Word2VecMLP(config['input_dim'], config['num_classes'],
                            config['hidden1'], config['hidden2'], config['dropout'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    encoder = joblib.load(models_dir / encoder_file)
    assert encoder.classes_.tolist() == checkpoint['classes']
    return model, encoder


def predict(text, method, models_dir=MODELS):
    models_dir = Path(models_dir)
    w2v = Word2Vec.load(str(models_dir / 'word2vec.model'))
    scaler = joblib.load(models_dir / 'scaler_w2v.pkl')
    tokens = simple_preprocess(text)
    known = sum(word in w2v.wv for word in tokens)
    if known == 0:
        raise ValueError('No hay palabras reconocidas por Word2Vec.')
    X = scaler.transform(document_vector(tokens, w2v).reshape(1, -1))
    if method == 'lr':
        model = joblib.load(models_dir / 'clasificador_word2vec.pkl')
        prediction = model.predict(X)[0]
    else:
        level = 'l1' if method == 'mlp-l1' else 'l2'
        model, encoder = load_mlp(level, models_dir)
        with torch.no_grad():
            index = model(torch.tensor(X, dtype=torch.float32)).argmax(dim=1).numpy()
        prediction = encoder.inverse_transform(index)[0]
        if method == 'mlp-grouped':
            hierarchy = pd.read_csv(RESULTS / 'jerarquia_EuroSciVoc.csv')
            mapping = dict(zip(hierarchy['label_l2'], hierarchy['label_l1']))
            prediction = mapping[prediction]
    return prediction, known / len(tokens)


def main():
    parser = argparse.ArgumentParser(description='CORDIS Word2Vec project classifier')
    parser.add_argument('--model', choices=['lr', 'mlp-l2', 'mlp-l1', 'mlp-grouped'], default='mlp-l2')
    parser.add_argument('--text', required=True)
    parser.add_argument('--retrained', action='store_true', help='Use locally retrained models')
    args = parser.parse_args()
    models_dir = BASE / 'models_retrained' if args.retrained else MODELS
    prediction, coverage = predict(args.text, args.model, models_dir)
    print('\nCORDIS - Word2Vec')
    print('-' * 40)
    print('Model:', args.model)
    print('Model source:', models_dir.name)
    print('Predicted category:', prediction)
    print(f'Vocabulary coverage: {coverage:.2%}')


if __name__ == '__main__':
    main()
