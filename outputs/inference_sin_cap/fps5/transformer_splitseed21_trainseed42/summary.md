# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/pointnettransformer_real_splits_FPS_v1/exp13_best_config/splitseed21_trainseed42/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 88 | 0.8868 | 0.8389 | 0.9286 | 0.8739 | 0.9002 | 0.8922 | 0.7137 | 0.7232 | 0.7863 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8922 | 0.6029 | 0.5825 | 0.8231 | 0.8970 | 0.8885 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
