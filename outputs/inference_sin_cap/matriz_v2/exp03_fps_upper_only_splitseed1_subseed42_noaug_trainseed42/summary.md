# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/matriz_v2/exp03_fps_upper_only_splitseed1_subseed42_noaug_trainseed42/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 88 | 0.9045 | 0.8624 | 0.9567 | 0.9212 | 0.9128 | 0.8871 | 0.7064 | 0.7278 | 0.8026 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8871 | 0.6049 | 0.5853 | 0.8476 | 0.9093 | 0.8787 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
