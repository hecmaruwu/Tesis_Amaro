# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/matriz_v2/exp03_fps_upper_only_splitseed100_subseed42_aug2_NATURAL_trainseed42/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 94 | 0.9267 | 0.8892 | 0.9650 | 0.9351 | 0.9377 | 0.8848 | 0.6663 | 0.7363 | 0.8112 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8848 | 0.6429 | 0.6266 | 0.8678 | 0.9224 | 0.8708 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
