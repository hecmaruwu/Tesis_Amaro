# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/ablation_noaugmentation/exp03_bs16_lr3e4_do05_bg003_amp_noaug/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.9003 | 0.8585 | 0.9515 | 0.9136 | 0.9124 | 0.9151 | 0.7341 | 0.7594 | 0.8375 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9151 | 0.6573 | 0.6390 | 0.8449 | 0.9114 | 0.9141 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
