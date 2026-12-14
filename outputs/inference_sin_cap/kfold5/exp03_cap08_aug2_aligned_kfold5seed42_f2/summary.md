# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/kfold5/exp03_cap08_aug2_aligned_kfold5seed42_f2/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 182 | 0.9273 | 0.8912 | 0.9572 | 0.9249 | 0.9346 | 0.9262 | 0.7416 | 0.7949 | 0.8404 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9262 | 0.6991 | 0.6832 | 0.8866 | 0.9329 | 0.9215 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
