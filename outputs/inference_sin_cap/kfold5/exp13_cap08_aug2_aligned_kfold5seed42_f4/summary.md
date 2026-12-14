# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/kfold5/exp13_cap08_aug2_aligned_kfold5seed42_f4/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 185 | 0.8796 | 0.8260 | 0.9202 | 0.8605 | 0.8910 | 0.9056 | 0.7292 | 0.7422 | 0.7903 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9056 | 0.6240 | 0.6038 | 0.8086 | 0.8901 | 0.9073 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
