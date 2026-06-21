import os
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from manual_ops import FEATURE_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--k_values", type=int, nargs="+", default=[1, 3, 5, 7, 9, 11, 15])
    args = ap.parse_args()

    csv_path = os.path.join(args.out_dir, "features.csv")
    df = pd.read_csv(csv_path)

    train_df = df[df.split == "train"]
    val_df = df[df.split == "val"]
    print(f"[train_knn] treino={len(train_df)} imagens | validação={len(val_df)} imagens")

    X_train, y_train = train_df[FEATURE_NAMES].values, train_df["label"].values
    X_val, y_val = val_df[FEATURE_NAMES].values, val_df["label"].values

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)

    results = []
    for k in args.k_values:
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance")
        knn.fit(X_train_s, y_train)
        acc = accuracy_score(y_val, knn.predict(X_val_s))
        results.append({"k": k, "val_accuracy": acc})
        print(f"  k={k:>2d}  acc_val={acc:.3f}")

    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(args.out_dir, "k_vs_accuracy.csv"), index=False)

    plt.figure(figsize=(5, 4))
    plt.plot(res_df.k, res_df.val_accuracy, marker="o")
    plt.xlabel("k (nº de vizinhos)")
    plt.ylabel("Acurácia na validação")
    plt.title("Estudo do hiperparâmetro k (KNN)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "k_vs_accuracy.png"), dpi=110)
    plt.close()

    best_k = int(res_df.loc[res_df.val_accuracy.idxmax(), "k"])
    print(f"[train_knn] melhor k = {best_k}")
    best_model = KNeighborsClassifier(n_neighbors=best_k, weights="distance")
    best_model.fit(X_train_s, y_train)

    joblib.dump({"model": best_model, "scaler": scaler, "best_k": best_k,
                 "feature_names": FEATURE_NAMES}, os.path.join(args.out_dir, "knn_model.joblib"))
    print(f"[train_knn] modelo salvo em {os.path.join(args.out_dir, 'knn_model.joblib')}")


if __name__ == "__main__":
    main()
