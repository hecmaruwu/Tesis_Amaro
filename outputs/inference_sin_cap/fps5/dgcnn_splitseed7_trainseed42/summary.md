# Inferencia sin control de fondo — dgcnn

- checkpoint: `outputs/dgcnn/dgcnn_real_splits_FPS_v1/exp06_best_config/splitseed7_trainseed42/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 92 | 0.9395 | 0.9252 | 0.9754 | 0.9622 | 0.9495 | 0.9261 | 0.7364 | 0.7966 | 0.8547 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9261 | 0.7043 | 0.6889 | 0.9073 | 0.9478 | 0.9200 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
