# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/kfold5/exp03_cap08_aug2_aligned_kfold5seed42_f0/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 179 | 0.8996 | 0.8588 | 0.9513 | 0.9151 | 0.9086 | 0.9219 | 0.7424 | 0.7694 | 0.8420 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9219 | 0.6729 | 0.6551 | 0.8422 | 0.9093 | 0.9226 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
