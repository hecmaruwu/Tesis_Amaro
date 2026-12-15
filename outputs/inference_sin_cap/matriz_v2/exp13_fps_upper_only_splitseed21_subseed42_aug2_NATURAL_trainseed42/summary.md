# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/matriz_v2/exp13_fps_upper_only_splitseed21_subseed42_aug2_NATURAL_trainseed42/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 88 | 0.8680 | 0.8093 | 0.9238 | 0.8690 | 0.8859 | 0.8723 | 0.6739 | 0.6914 | 0.7863 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8723 | 0.5861 | 0.5659 | 0.7814 | 0.8728 | 0.8696 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
