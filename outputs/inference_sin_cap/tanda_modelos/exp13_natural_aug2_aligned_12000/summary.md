# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/aug_aligned_check/exp13_natural_aug2_aligned_12000/best.pt`
- N = 12000, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.8731 | 0.8137 | 0.9206 | 0.8573 | 0.8929 | 0.8895 | 0.6737 | 0.7363 | 0.8070 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8895 | 0.6338 | 0.6156 | 0.7995 | 0.8841 | 0.8887 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
