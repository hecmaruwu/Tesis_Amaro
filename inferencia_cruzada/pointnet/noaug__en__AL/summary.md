# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/ablation_noaugmentation/exp03_bs16_lr3e4_do05_bg003_amp_noaug/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.9029 | 0.8622 | 0.9512 | 0.9123 | 0.9143 | 0.9160 | 0.7345 | 0.7612 | 0.8391 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9160 | 0.6606 | 0.6424 | 0.8480 | 0.9134 | 0.9148 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
