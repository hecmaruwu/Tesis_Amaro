# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/aug_aligned_multisplit/exp13_natural_aug2_aligned_splitseed1/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 88 | 0.8737 | 0.8139 | 0.9214 | 0.8592 | 0.8924 | 0.8660 | 0.6346 | 0.7106 | 0.7835 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8660 | 0.6087 | 0.5910 | 0.7977 | 0.8824 | 0.8574 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
