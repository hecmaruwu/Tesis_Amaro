# Inferencia sin control de fondo — dgcnn

- checkpoint: `outputs/dgcnn/ablation_noaugmentation/exp01_random8192_bs8_lr2e4_k20_emb768_bg003_noaug_gpu1/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.9220 | 0.8973 | 0.9580 | 0.9332 | 0.9373 | 0.9337 | 0.7467 | 0.7873 | 0.8546 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9337 | 0.7146 | 0.6990 | 0.8849 | 0.9359 | 0.9322 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
