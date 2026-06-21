# Relatorio de analise e interpretacao (CNN)

- Acuracia da CNN na validacao: **0.898** (lr=0.001, dropout=0.3, img_size=96)
- Classe com pior f1-score: **table** (0.829) - ver `cnn_confusion_matrix.png` para identificar com qual classe ela e confundida.
- Gap treino-validacao final pequeno (0.11), sem overfitting evidente.

- Ver `cnn_hparam_search.csv` para a comparacao entre as combinacoes de taxa de aprendizado/dropout testadas, e `cnn_training_curves.png` para a evolucao de loss/acuracia por epoca do modelo final.
- Ver `compression_demo/*.png` e `compression_results.csv` para a relacao entre taxa de compressao (coeficientes DCT mantidos) e qualidade da reconstrucao (PSNR).
