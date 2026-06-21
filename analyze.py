import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
import cv2
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

from cnn_model import FurnitureCNN


def plot_confusion_matrix(cm, labels, out_path, title):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("Predito"); ax.set_ylabel("Real"); ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(out_path, dpi=110); plt.close(fig)


def plot_prediction_samples(paths, y_true, y_pred, out_path, n_per_class=2):
    classes = sorted(set(y_true))
    fig, axs = plt.subplots(len(classes), n_per_class, figsize=(3 * n_per_class, 3 * len(classes)))
    if len(classes) == 1:
        axs = np.array([axs])
    for i, cls in enumerate(classes):
        idxs = [k for k, t in enumerate(y_true) if t == cls][:n_per_class]
        for j, idx in enumerate(idxs):
            img = cv2.cvtColor(cv2.imread(paths[idx]), cv2.COLOR_BGR2RGB)
            ax = axs[i, j] if n_per_class > 1 else axs[i]
            ax.imshow(img)
            ok = y_pred[idx] == cls
            ax.set_title(f"real={cls}\npred={y_pred[idx]} [{'OK' if ok else 'ERRO'}]",
                         fontsize=9, color="green" if ok else "red")
            ax.axis("off")
        for j in range(len(idxs), n_per_class):
            ax = axs[i, j] if n_per_class > 1 else axs[i]
            ax.axis("off")
    fig.tight_layout(); fig.savefig(out_path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(os.path.join(args.out_dir, "cnn_model.pt"), map_location=device)
    classes = ckpt["classes"]
    model = FurnitureCNN(len(classes), ckpt["in_channels"], ckpt["img_size"], ckpt["dropout"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    cnn_dir = os.path.join(args.out_dir, "cnn_data")
    X_val = np.load(os.path.join(cnn_dir, "val_X.npy")).astype(np.float32) / 255.0
    y_val_idx = np.load(os.path.join(cnn_dir, "val_y.npy"))
    with open(os.path.join(cnn_dir, "val_paths.json"), encoding="utf-8") as f:
        val_paths = json.load(f)

    with torch.no_grad():
        logits = model(torch.from_numpy(X_val).to(device))
        pred_idx = logits.argmax(1).cpu().numpy()

    y_true = [classes[i] for i in y_val_idx]
    y_pred = [classes[i] for i in pred_idx]

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    report = classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0)

    plot_confusion_matrix(cm, classes, os.path.join(args.out_dir, "cnn_confusion_matrix.png"),
                           "Matriz de confusao - CNN (validacao)")
    pd.DataFrame(report).transpose().to_csv(os.path.join(args.out_dir, "cnn_classification_report.csv"))
    plot_prediction_samples(val_paths, y_true, y_pred,
                             os.path.join(args.out_dir, "cnn_predictions_sample.png"))

    knn_acc = None
    knn_csv = os.path.join(args.out_dir, "k_vs_accuracy.csv")
    if os.path.exists(knn_csv):
        knn_acc = pd.read_csv(knn_csv)["val_accuracy"].max()

    worst = pd.Series(report).drop(["accuracy", "macro avg", "weighted avg"], errors="ignore")
    f1s = {k: v["f1-score"] for k, v in worst.items()}
    worst_cls = min(f1s, key=f1s.get) if f1s else None

    hist_csv = os.path.join(args.out_dir, "cnn_training_history.csv")
    overfit_note = ""
    if os.path.exists(hist_csv):
        hist = pd.read_csv(hist_csv)
        gap = hist.train_acc.iloc[-1] - hist.val_acc.iloc[-1]
        if gap > 0.15:
            overfit_note = (f"- O treino terminou com gap treino-validacao de {gap:.2f}, sinal de "
                             "overfitting: considere mais dados, data augmentation ou mais dropout.\n")
        else:
            overfit_note = f"- Gap treino-validacao final pequeno ({gap:.2f}), sem overfitting evidente.\n"

    lines = ["# Relatorio de analise e interpretacao (CNN)\n\n"]
    lines.append(f"- Acuracia da CNN na validacao: **{acc:.3f}** "
                 f"(lr={ckpt['lr']}, dropout={ckpt['dropout']}, img_size={ckpt['img_size']})\n")
    if knn_acc is not None:
        lines.append(f"- Acuracia do baseline KNN (sobre features manuais): **{knn_acc:.3f}**. "
                      f"A CNN {'superou' if acc > knn_acc else 'NAO superou'} o baseline em "
                      f"{abs(acc - knn_acc):.3f} pontos, o que e esperado pois ela aprende padroes "
                      "espaciais diretamente da imagem em vez de depender de um vetor fixo "
                      "de estatisticas resumidas.\n")
    if worst_cls:
        lines.append(f"- Classe com pior f1-score: **{worst_cls}** ({f1s[worst_cls]:.3f}) - ver "
                      "`cnn_confusion_matrix.png` para identificar com qual classe ela e confundida.\n")
    lines.append(overfit_note)
    lines.append("\n- Ver `cnn_hparam_search.csv` para a comparacao entre as combinacoes de "
                 "taxa de aprendizado/dropout testadas, e `cnn_training_curves.png` para a "
                 "evolucao de loss/acuracia por epoca do modelo final.\n")
    lines.append("- Ver `compression_demo/*.png` e `compression_results.csv` para a relacao entre "
                 "taxa de compressao (coeficientes DCT mantidos) e qualidade da reconstrucao (PSNR).\n")

    with open(os.path.join(args.out_dir, "analysis_report.md"), "w", encoding="utf-8") as f:
        f.writelines(lines)

    print(f"[analyze] acuracia CNN (validacao): {acc:.3f}")
    if knn_acc is not None:
        print(f"[analyze] acuracia KNN baseline (validacao): {knn_acc:.3f}")
    print("[analyze] arquivos gerados: cnn_confusion_matrix.png, cnn_classification_report.csv, "
          "cnn_predictions_sample.png, analysis_report.md")


if __name__ == "__main__":
    main()
