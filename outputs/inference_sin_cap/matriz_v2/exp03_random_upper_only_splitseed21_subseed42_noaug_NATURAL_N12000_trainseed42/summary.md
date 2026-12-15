# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/matriz_v2/exp03_random_upper_only_splitseed21_subseed42_noaug_NATURAL_N12000_trainseed42/best.pt`
- N = 12000, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 88 | 0.8701 | 0.8224 | 0.9380 | 0.8996 | 0.8904 | 0.8452 | 0.6471 | 0.6592 | 0.7592 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8452 | 0.5579 | 0.5385 | 0.7954 | 0.8678 | 0.8299 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
