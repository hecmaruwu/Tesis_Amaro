# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/kfold5/exp03_cap08_aug2_aligned_kfold5seed42_f1/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 180 | 0.9254 | 0.8892 | 0.9606 | 0.9286 | 0.9352 | 0.9197 | 0.7340 | 0.7845 | 0.8372 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9197 | 0.6824 | 0.6658 | 0.8831 | 0.9324 | 0.9143 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
