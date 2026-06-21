# Pipeline de Classificação de Móveis (Visual Learning Pipeline)

Projeto dividido em 4 scripts. As técnicas clássicas (espacial, frequência,
compressão, descrição) estão implementadas manualmente em `manual_ops.py`; só
leitura/escrita/resize de imagem usam OpenCV. O modelo principal de ML é uma
**CNN** (PyTorch), com um **KNN sobre features manuais** mantido como baseline
de comparação (ver justificativa abaixo).

## Por que CNN em vez de KNN?
O KNN classifica usando distância sobre um vetor pequeno de 11 estatísticas
(média, entropia, energia DCT, densidade de bordas etc.) — ele resume a imagem
em poucos números e não "vê" a forma/textura dos objetos, por isso fica
limitado (~45-50% de acurácia no teste com este dataset). A CNN aprende seus
próprios filtros convolucionais diretamente sobre a imagem (já pré-processada:
cinza realçado + bordas Sobel), capturando padrões espaciais — o esperado é
acurácia bem superior à do KNN. Por isso o KNN foi mantido só como baseline
para comparação no relatório, e a CNN é o pipeline principal.

## Estrutura esperada do dataset
```
data/img/
  train/
    bed/ chair/ sofa/ swivelchair/ table/   (*.jpg)
  val/
    bed/ chair/ sofa/ swivelchair/ table/
```
Se seu dataset estiver em `furniture-images/img/...`, aponte `--data_dir` para
essa pasta (a estrutura train/<classe> e val/<classe> precisa ser igual).

## Como executar

```bash
pip install opencv-python-headless numpy pandas scikit-learn matplotlib joblib torch

# 1) Pré-processamento: extrai features (KNN/EDA) E tensores de imagem (CNN) p/ TODAS as imagens
python preprocessing.py --data_dir data/img --out_dir outputs --img_size 96

# 2) Treinamento da CNN (modelo principal) + estudo de hiperparâmetros (lr, dropout)
python train_cnn.py --out_dir outputs --search_epochs 5 --final_epochs 20

# 3) Baseline KNN (opcional, só para comparação no relatório)
python train_knn.py --out_dir outputs

# 4) Análise e interpretação dos resultados (CNN + comparação com o KNN, se existir)
python analyze.py --out_dir outputs
```

Se tiver GPU disponível, `train_cnn.py` usa CUDA automaticamente; em CPU, com
~4000 imagens 96x96 e a CNN pequena definida em `cnn_model.py`, o treino final
(20 épocas) deve levar poucos minutos.

## O que cada técnica do enunciado cobre

| Requisito                          | Onde está implementado |
|------------------------------------|--------------------------|
| Transformação domínio espacial      | `to_gray_manual`, `contrast_stretch_manual`, `sobel_edges_manual` (convolução manual) |
| Transformação domínio da frequência | `dct2_manual` / `idct2_manual` (matriz DCT-II derivada da fórmula) |
| Compressão                          | `dct_compress_reconstruct` — quantiza coeficientes DCT e mede PSNR x taxa de compressão |
| Descrição/representação            | `histogram_manual`, `entropy_manual`, `skewness_manual`, `kurtosis_manual` |
| Aprendizado de máquina (principal)  | CNN (PyTorch) em `train_cnn.py`, recebendo o tensor [cinza, bordas Sobel] já pré-processado manualmente |
| Aprendizado de máquina (baseline)   | KNN (scikit-learn) em `train_knn.py`, sobre as 11 features manuais |

## Saídas geradas em `outputs/`
- `features.csv` — vetor de 11 features por imagem (todo o dataset, usado pelo KNN/EDA)
- `cnn_data/` — tensores `[cinza, bordas Sobel]` por split, prontos para a CNN
- `sample_visuals/<classe>.png` — original | cinza | bordas (1 por classe)
- `compression_demo/<classe>.png` + `compression_results.csv` — PSNR x compressão DCT
- `cnn_model.pt`, `cnn_hparam_search.csv`, `cnn_training_curves.png/.csv` — modelo, busca de hiperparâmetros e curvas de treino
- `cnn_confusion_matrix.png`, `cnn_classification_report.csv`, `cnn_predictions_sample.png`
- `knn_model.joblib`, `k_vs_accuracy.png/.csv` — baseline KNN (opcional)
- `analysis_report.md` — interpretação automática (acurácia, comparação CNN x KNN, overfitting, classe mais difícil)

## Justificativa dos hiperparâmetros da CNN
`train_cnn.py` testa 3 combinações de taxa de aprendizado e dropout (poucas
épocas cada) e escolhe a de melhor acurácia de validação para o treino final
mais longo (ver `cnn_hparam_search.csv`). A arquitetura (3 blocos
conv+batchnorm+pool, projetada em `cnn_model.py`) foi mantida pequena de
propósito: o dataset tem poucas centenas/milhares de imagens por classe, então
uma rede muito profunda tenderia a overfitar; `cnn_training_curves.png` deixa
visível se isso está ocorrendo (gap entre curva de treino e validação).

