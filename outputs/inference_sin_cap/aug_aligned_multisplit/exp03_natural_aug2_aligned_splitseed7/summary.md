# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/aug_aligned_multisplit/exp03_natural_aug2_aligned_splitseed7/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 92 | 0.8701 | 0.8274 | 0.9321 | 0.8970 | 0.8799 | 0.8912 | 0.6792 | 0.7475 | 0.8345 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8912 | 0.6493 | 0.6324 | 0.7918 | 0.8607 | 0.8868 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
