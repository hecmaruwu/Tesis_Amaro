# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/matriz_v2/exp13_random_upper_only_splitseed7_subseed42_aug2_ALIGNED_NATURAL_N12000_trainseed42/best.pt`
- N = 12000, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 92 | 0.8564 | 0.8038 | 0.9012 | 0.8477 | 0.8702 | 0.8838 | 0.6781 | 0.7286 | 0.7915 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8838 | 0.6312 | 0.6137 | 0.7799 | 0.8486 | 0.8758 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
