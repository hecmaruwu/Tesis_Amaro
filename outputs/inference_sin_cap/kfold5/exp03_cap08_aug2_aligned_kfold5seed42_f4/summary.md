# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/kfold5/exp03_cap08_aug2_aligned_kfold5seed42_f4/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 185 | 0.9091 | 0.8720 | 0.9511 | 0.9139 | 0.9205 | 0.9178 | 0.7351 | 0.7682 | 0.8280 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9178 | 0.6679 | 0.6502 | 0.8585 | 0.9190 | 0.9155 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
