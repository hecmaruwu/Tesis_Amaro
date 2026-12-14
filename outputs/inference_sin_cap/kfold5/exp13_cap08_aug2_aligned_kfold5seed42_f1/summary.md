# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/kfold5/exp13_cap08_aug2_aligned_kfold5seed42_f1/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 180 | 0.8976 | 0.8417 | 0.9320 | 0.8772 | 0.9111 | 0.9014 | 0.7207 | 0.7433 | 0.7989 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9014 | 0.6264 | 0.6070 | 0.8400 | 0.9077 | 0.8971 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
