import argparse
import copy
import random

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

from gensim.models import Word2Vec
from gensim.utils import simple_preprocess

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, accuracy_score

from torch.utils.data import DataLoader, TensorDataset

from predict import BASE, RESULTS, Word2VecMLP, document_vector


SEED = 42
EPOCHS = 30
BATCH_SIZE = 256


def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def train_mlp(X_train, y_train, X_val, y_val, level, output):

    set_seed()

    encoder = LabelEncoder()

    y_train = encoder.fit_transform(y_train)
    y_val = encoder.transform(y_val)

    num_classes = len(encoder.classes_)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=y_train
    )

    weights = torch.tensor(
        np.sqrt(weights),
        dtype=torch.float32
    )

    config = {
        "input_dim": 200,
        "hidden1": 256,
        "hidden2": 128,
        "num_classes": num_classes,
        "dropout": 0.0,
        "weight_decay": 0.0,
        "learning_rate": 0.0005,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "seed": SEED
    }

    if level == "L1":

        model = nn.Sequential(
            nn.Linear(200, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

        model_file = "mlp_L1.pth"
        encoder_file = "label_encoder_L1.pkl"

    else:

        model = Word2VecMLP(
            input_dim=200,
            num_classes=num_classes,
            hidden1=256,
            hidden2=128,
            dropout=0.0
        )

        model_file = "mlp_optimizada.pth"
        encoder_file = "label_encoder_mlp_optimizada.pkl"

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )

    loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )

    X_val_tensor = torch.tensor(
        X_val,
        dtype=torch.float32
    )

    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0005,
        weight_decay=0.0
    )

    best_f1 = -1
    best_state = None
    best_epoch = 0

    history = []

    for epoch in range(1, EPOCHS + 1):

        model.train()

        for X_batch, y_batch in loader:

            optimizer.zero_grad()

            logits = model(X_batch)

            loss = criterion(logits, y_batch)

            loss.backward()

            optimizer.step()

        model.eval()

        with torch.no_grad():

            predictions = model(
                X_val_tensor
            ).argmax(dim=1).numpy()

        macro_f1 = f1_score(
            y_val,
            predictions,
            labels=np.arange(num_classes),
            average="macro",
            zero_division=0
        )

        accuracy = accuracy_score(
            y_val,
            predictions
        )

        history.append({
            "epoch": epoch,
            "macro_f1": macro_f1,
            "accuracy": accuracy
        })

        print(
            f"{level} | Epoch {epoch:02d}/{EPOCHS} "
            f"| F1: {macro_f1:.6f} "
            f"| Accuracy: {accuracy:.6f}"
        )

        if macro_f1 > best_f1:

            best_f1 = macro_f1
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

    torch.save({
        "model_state_dict": best_state,
        "config": config,
        "classes": encoder.classes_.tolist(),
        "class_weights": weights.tolist(),
        "best_epoch": best_epoch
    }, output / model_file)

    joblib.dump(
        encoder,
        output / encoder_file
    )

    pd.DataFrame(history).to_csv(
        output / f"historial_{level}.csv",
        index=False
    )

    print(f"\nBest {level} epoch: {best_epoch}")
    print(f"Best validation F1: {best_f1:.6f}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        default=str(BASE.parent / "data" / "train.csv")
    )

    parser.add_argument(
        "--validation",
        default=str(BASE.parent / "data" / "validation.csv")
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4
    )

    args = parser.parse_args()

    set_seed()

    output = BASE / "models_retrained"
    output.mkdir(exist_ok=True)

    print("Loading datasets...")

    train = pd.read_csv(args.train)
    val = pd.read_csv(args.validation)

    tokens_train = [
        simple_preprocess(text)
        for text in train["summary"].fillna("")
    ]

    tokens_val = [
        simple_preprocess(text)
        for text in val["summary"].fillna("")
    ]

    print("Training Word2Vec...")

    w2v = Word2Vec(
        sentences=tokens_train,
        vector_size=200,
        window=5,
        min_count=5,
        sg=1,
        workers=args.workers,
        epochs=10,
        seed=SEED
    )

    w2v.save(str(output / "word2vec.model"))

    print("Vocabulary size:", len(w2v.wv))

    X_train = np.array([
        document_vector(t, w2v)
        for t in tokens_train
    ])

    X_val = np.array([
        document_vector(t, w2v)
        for t in tokens_val
    ])

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    joblib.dump(
        scaler,
        output / "scaler_w2v.pkl"
    )

    y_train = train["label_l2"].to_numpy()
    y_val = val["label_l2"].to_numpy()

    print("\nTraining logistic regression...")

    lr = LogisticRegression(
        C=0.01,
        max_iter=2000,
        class_weight="balanced",
        random_state=SEED
    )

    lr.fit(X_train, y_train)

    pred_lr = lr.predict(X_val)

    print(
        "LR validation Macro-F1:",
        f1_score(
            y_val,
            pred_lr,
            average="macro",
            labels=lr.classes_,
            zero_division=0
        )
    )

    print(
        "LR validation Accuracy:",
        accuracy_score(y_val, pred_lr)
    )

    joblib.dump(
        lr,
        output / "clasificador_word2vec.pkl"
    )

    print("\nTraining MLP L2...")

    train_mlp(
        X_train, y_train,
        X_val, y_val,
        "L2", output
    )

    hierarchy = pd.read_csv(
        RESULTS / "jerarquia_EuroSciVoc.csv"
    )

    mapping = dict(zip(
        hierarchy["label_l2"],
        hierarchy["label_l1"]
    ))

    y_train_l1 = np.array([
        mapping[label] for label in y_train
    ])

    y_val_l1 = np.array([
        mapping[label] for label in y_val
    ])

    print("\nTraining MLP L1...")

    train_mlp(
        X_train, y_train_l1,
        X_val, y_val_l1,
        "L1", output
    )

    print("\nTRAINING COMPLETED")
    print("Models saved to:", output)


if __name__ == "__main__":
    main()