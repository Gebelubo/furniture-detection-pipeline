import os
import json
import argparse
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from manual_ops import (
    to_gray_manual, contrast_stretch_manual, sobel_edges_manual,
    extract_feature_vector, FEATURE_NAMES, dct_compress_reconstruct,
)


def list_images(data_dir):
    rows = []
    for split in ["train", "val"]:
        split_dir = os.path.join(data_dir, split)
        if not os.path.isdir(split_dir):
            continue
        for cls in sorted(os.listdir(split_dir)):
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fname in sorted(os.listdir(cls_dir)):
                if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    rows.append((os.path.join(cls_dir, fname), split, cls))
    return rows


def process_image(path, img_size):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.resize(img, (img_size, img_size))
    gray_f = contrast_stretch_manual(to_gray_manual(img))
    gray_u8 = gray_f.astype(np.uint8)
    mag, _, _ = sobel_edges_manual(gray_f)
    feats = extract_feature_vector(gray_u8)
    return gray_u8, mag.astype(np.uint8), feats


def save_sample_visuals(out_dir, rows, img_size):
    vis_dir = os.path.join(out_dir, "sample_visuals")
    os.makedirs(vis_dir, exist_ok=True)
    seen = set()
    classes = sorted({c for _, _, c in rows})
    for path, split, cls in rows:
        if cls in seen or split != "train":
            continue
        seen.add(cls)
        img = cv2.resize(cv2.imread(path), (img_size, img_size))
        gray_f = contrast_stretch_manual(to_gray_manual(img))
        mag, _, _ = sobel_edges_manual(gray_f)
        fig, axs = plt.subplots(1, 3, figsize=(9, 3))
        axs[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); axs[0].set_title("Original")
        axs[1].imshow(gray_f, cmap="gray"); axs[1].set_title("Cinza (manual)")
        axs[2].imshow(mag, cmap="gray"); axs[2].set_title("Bordas Sobel (manual)")
        for a in axs:
            a.axis("off")
        fig.suptitle(cls); fig.tight_layout()
        fig.savefig(os.path.join(vis_dir, f"{cls}.png"), dpi=110)
        plt.close(fig)
        if len(seen) == len(classes):
            break


def run_compression_demo(out_dir, rows, img_size):
    comp_dir = os.path.join(out_dir, "compression_demo")
    os.makedirs(comp_dir, exist_ok=True)
    keeps = [2, 4, 8, 16, 32]
    records = []
    seen = set()
    classes = sorted({c for _, _, c in rows})
    for path, split, cls in rows:
        if cls in seen or split != "train":
            continue
        seen.add(cls)
        img = cv2.resize(cv2.imread(path), (img_size, img_size))
        gray = contrast_stretch_manual(to_gray_manual(img))
        N = 32
        small = cv2.resize(gray.astype(np.uint8), (N, N)).astype(np.float64)
        fig, axs = plt.subplots(1, len(keeps) + 1, figsize=(3 * (len(keeps) + 1), 3))
        axs[0].imshow(small, cmap="gray"); axs[0].set_title("Original"); axs[0].axis("off")
        for i, k in enumerate(keeps):
            recon, psnr, ratio = dct_compress_reconstruct(small, keep=k)
            axs[i + 1].imshow(np.clip(recon, 0, 255), cmap="gray")
            axs[i + 1].set_title(f"keep={k}x{k}\nPSNR={psnr:.1f}dB")
            axs[i + 1].axis("off")
            records.append({"classe": cls, "keep": k, "compressao_frac": ratio, "psnr_db": psnr})
        fig.suptitle(f"Compressao via DCT (quantizacao) - {cls}")
        fig.tight_layout()
        fig.savefig(os.path.join(comp_dir, f"{cls}.png"), dpi=110)
        plt.close(fig)
        if len(seen) == len(classes):
            break
    pd.DataFrame(records).to_csv(os.path.join(out_dir, "compression_results.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/img")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--img_size", type=int, default=96,
                     help="usado tanto no vetor de features (EDA/KNN) quanto no tensor da CNN")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = list_images(args.data_dir)
    print(f"[preprocessing] {len(rows)} imagens encontradas em {args.data_dir}")

    classes_sorted = sorted({c for _, _, c in rows})
    label_to_idx = {c: i for i, c in enumerate(classes_sorted)}

    records = []
    cnn_store = {"train": {"X": [], "y": [], "paths": []}, "val": {"X": [], "y": [], "paths": []}}

    for path, split, cls in rows:
        result = process_image(path, args.img_size)
        if result is None:
            print(f"  aviso: falha ao ler {path}")
            continue
        gray_u8, mag_u8, feats = result
        records.append([path, split, cls] + feats.tolist())
        cnn_store[split]["X"].append(np.stack([gray_u8, mag_u8])) 
        cnn_store[split]["y"].append(label_to_idx[cls])
        cnn_store[split]["paths"].append(path)

    cols = ["filepath", "split", "label"] + FEATURE_NAMES
    df = pd.DataFrame(records, columns=cols)
    df.to_csv(os.path.join(args.out_dir, "features.csv"), index=False)
    print(f"[preprocessing] features.csv salvo  shape={df.shape}")

    cnn_dir = os.path.join(args.out_dir, "cnn_data")
    os.makedirs(cnn_dir, exist_ok=True)
    with open(os.path.join(cnn_dir, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump(label_to_idx, f, ensure_ascii=False, indent=2)
    for split in ["train", "val"]:
        store = cnn_store[split]
        X = np.stack(store["X"]).astype(np.uint8) if store["X"] else \
            np.zeros((0, 2, args.img_size, args.img_size), dtype=np.uint8)
        y = np.array(store["y"], dtype=np.int64)
        np.save(os.path.join(cnn_dir, f"{split}_X.npy"), X)
        np.save(os.path.join(cnn_dir, f"{split}_y.npy"), y)
        with open(os.path.join(cnn_dir, f"{split}_paths.json"), "w", encoding="utf-8") as f:
            json.dump(store["paths"], f, ensure_ascii=False, indent=2)
        print(f"[preprocessing] cnn_data/{split}_X.npy shape={X.shape}")

    save_sample_visuals(args.out_dir, rows, args.img_size)
    run_compression_demo(args.out_dir, rows, args.img_size)
    print("[preprocessing] visuais de amostra e demo de compressao salvos.")


if __name__ == "__main__":
    main()
