# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/pointnettransformer_real_splits_FPS_v1/exp13_best_config/splitseed42_trainseed42/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.8919 | 0.8442 | 0.9384 | 0.8878 | 0.9040 | 0.8873 | 0.7081 | 0.7207 | 0.7826 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8873 | 0.5970 | 0.5766 | 0.8296 | 0.9003 | 0.8815 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
