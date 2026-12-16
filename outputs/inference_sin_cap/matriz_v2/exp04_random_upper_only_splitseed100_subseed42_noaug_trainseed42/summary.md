# Inferencia sin control de fondo — pointnetpp

- checkpoint: `outputs/pointnetpp/matriz_v2/exp04_random_upper_only_splitseed100_subseed42_noaug_trainseed42/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 94 | 0.9264 | 0.8946 | 0.9597 | 0.9239 | 0.9351 | 0.9331 | 0.7469 | 0.8022 | 0.8461 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9331 | 0.7140 | 0.6984 | 0.8827 | 0.9352 | 0.9318 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
