# Relatorio de analise e interpretacao (CNN)

- Acuracia da CNN na validacao: **0.903** (lr=0.001, dropout=0.5, img_size=96)
- Acuracia do baseline KNN (sobre features manuais): **0.506**. A CNN superou o baseline em 0.397 pontos, o que e esperado pois ela aprende padroes espaciais diretamente da imagem em vez de depender de um vetor fixo de estatisticas resumidas.
- Classe com pior f1-score: **table** (0.792) - ver `cnn_confusion_matrix.png` para identificar com qual classe ela e confundida.
- Gap treino-validacao final pequeno (0.06), sem overfitting evidente.

- Ver `cnn_hparam_search.csv` para a comparacao entre as combinacoes de taxa de aprendizado/dropout testadas, e `cnn_training_curves.png` para a evolucao de loss/acuracia por epoca do modelo final.
- Ver `compression_demo/*.png` e `compression_results.csv` para a relacao entre taxa de compressao (coeficientes DCT mantidos) e qualidade da reconstrucao (PSNR).
