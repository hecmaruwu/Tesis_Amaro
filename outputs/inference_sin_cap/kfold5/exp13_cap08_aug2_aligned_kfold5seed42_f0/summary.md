# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/kfold5/exp13_cap08_aug2_aligned_kfold5seed42_f0/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 179 | 0.8694 | 0.8072 | 0.9227 | 0.8652 | 0.8824 | 0.8904 | 0.7157 | 0.7129 | 0.7798 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8904 | 0.5925 | 0.5712 | 0.7957 | 0.8812 | 0.8905 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
