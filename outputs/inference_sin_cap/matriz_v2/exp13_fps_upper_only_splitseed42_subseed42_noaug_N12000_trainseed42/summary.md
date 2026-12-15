# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/matriz_v2/exp13_fps_upper_only_splitseed42_subseed42_noaug_N12000_trainseed42/best.pt`
- N = 12000, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.8696 | 0.8060 | 0.9284 | 0.8713 | 0.8866 | 0.8672 | 0.6912 | 0.6878 | 0.7676 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8672 | 0.5542 | 0.5323 | 0.7997 | 0.8835 | 0.8609 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
