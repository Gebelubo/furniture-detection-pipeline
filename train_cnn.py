import os
import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

from cnn_model import FurnitureCNN


def load_split(cnn_dir, split):
    X = np.load(os.path.join(cnn_dir, f"{split}_X.npy")).astype(np.float32) / 255.0
    y = np.load(os.path.join(cnn_dir, f"{split}_y.npy")).astype(np.int64)
    return torch.from_numpy(X), torch.from_numpy(y)


def run_epoch(model, loader, optimizer, criterion, device, train):
    model.train() if train else model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if train:
                optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * xb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
            n += xb.size(0)
    return total_loss / max(n, 1), correct / max(n, 1)


def train_model(model, train_loader, val_loader, device, lr, epochs, weight_decay=1e-4, log=True):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    history, best_acc, best_state = [], 0.0, None
    for ep in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, optimizer, criterion, device, True)
        val_loss, val_acc = run_epoch(model, val_loader, optimizer, criterion, device, False)
        history.append({"epoch": ep, "train_loss": tr_loss, "train_acc": tr_acc,
                         "val_loss": val_loss, "val_acc": val_acc})
        if log:
            print(f"    ep{ep:>2d}  train_loss={tr_loss:.3f} train_acc={tr_acc:.3f} "
                  f"val_loss={val_loss:.3f} val_acc={val_acc:.3f}")
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    return history, best_acc, best_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--search_epochs", type=int, default=5)
    ap.add_argument("--final_epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_cnn] device = {device}")

    cnn_dir = os.path.join(args.out_dir, "cnn_data")
    with open(os.path.join(cnn_dir, "label_map.json"), encoding="utf-8") as f:
        label_to_idx = json.load(f)
    classes = sorted(label_to_idx, key=label_to_idx.get)
    n_classes = len(classes)

    X_train, y_train = load_split(cnn_dir, "train")
    X_val, y_val = load_split(cnn_dir, "val")
    img_size, in_ch = X_train.shape[-1], X_train.shape[1]
    print(f"[train_cnn] treino={len(X_train)} val={len(X_val)} img_size={img_size} canais={in_ch}")

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=args.batch_size, shuffle=False)

    grid = [
        {"lr": 1e-3, "dropout": 0.3},
        {"lr": 1e-3, "dropout": 0.5},
        {"lr": 3e-4, "dropout": 0.3},
    ]
    search_results = []
    for cfg in grid:
        print(f"[train_cnn] testando config {cfg}")
        torch.manual_seed(0)
        model = FurnitureCNN(n_classes, in_ch, img_size, cfg["dropout"]).to(device)
        _, best_acc, _ = train_model(model, train_loader, val_loader, device,
                                      cfg["lr"], args.search_epochs, log=False)
        search_results.append({**cfg, "best_val_acc": best_acc})
        print(f"    -> best_val_acc={best_acc:.3f}")

    search_df = pd.DataFrame(search_results)
    search_df.to_csv(os.path.join(args.out_dir, "cnn_hparam_search.csv"), index=False)
    best_cfg = search_results[int(search_df.best_val_acc.idxmax())]
    print(f"[train_cnn] melhor configuração: {best_cfg}")

    torch.manual_seed(0)
    model = FurnitureCNN(n_classes, in_ch, img_size, best_cfg["dropout"]).to(device)
    history, best_val_acc, best_state = train_model(
        model, train_loader, val_loader, device, best_cfg["lr"], args.final_epochs, log=True)
    model.load_state_dict(best_state)

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(os.path.join(args.out_dir, "cnn_training_history.csv"), index=False)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].plot(hist_df.epoch, hist_df.train_loss, label="treino")
    axs[0].plot(hist_df.epoch, hist_df.val_loss, label="validação")
    axs[0].set_title("Loss"); axs[0].set_xlabel("época"); axs[0].legend(); axs[0].grid(alpha=.3)
    axs[1].plot(hist_df.epoch, hist_df.train_acc, label="treino")
    axs[1].plot(hist_df.epoch, hist_df.val_acc, label="validação")
    axs[1].set_title("Acurácia"); axs[1].set_xlabel("época"); axs[1].legend(); axs[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "cnn_training_curves.png"), dpi=110)
    plt.close(fig)

    torch.save({
        "state_dict": model.state_dict(), "classes": classes, "img_size": img_size,
        "in_channels": in_ch, "dropout": best_cfg["dropout"], "lr": best_cfg["lr"],
        "best_val_acc": best_val_acc,
    }, os.path.join(args.out_dir, "cnn_model.pt"))
    print(f"[train_cnn] modelo final salvo. melhor val_acc={best_val_acc:.3f}")


if __name__ == "__main__":
    main()
