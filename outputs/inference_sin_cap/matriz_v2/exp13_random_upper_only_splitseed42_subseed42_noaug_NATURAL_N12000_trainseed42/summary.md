# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/matriz_v2/exp13_random_upper_only_splitseed42_subseed42_noaug_NATURAL_N12000_trainseed42/best.pt`
- N = 12000, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.8655 | 0.8051 | 0.9222 | 0.8615 | 0.8880 | 0.8810 | 0.6669 | 0.7198 | 0.8001 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8810 | 0.6128 | 0.5938 | 0.7875 | 0.8765 | 0.8791 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
