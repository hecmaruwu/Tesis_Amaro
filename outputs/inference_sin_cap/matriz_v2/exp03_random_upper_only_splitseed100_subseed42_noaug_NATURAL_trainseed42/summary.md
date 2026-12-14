# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/matriz_v2/exp03_random_upper_only_splitseed100_subseed42_noaug_NATURAL_trainseed42/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 94 | 0.8951 | 0.8523 | 0.9533 | 0.9214 | 0.9076 | 0.8940 | 0.6848 | 0.7412 | 0.8349 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8940 | 0.6499 | 0.6329 | 0.8243 | 0.8909 | 0.8878 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
