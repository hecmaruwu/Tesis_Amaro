# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/aug_aligned_check/exp13_cap08_aug2_aligned/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.8901 | 0.8399 | 0.9314 | 0.8763 | 0.9045 | 0.9062 | 0.7268 | 0.7473 | 0.7991 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9062 | 0.6328 | 0.6134 | 0.8299 | 0.9022 | 0.9049 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
