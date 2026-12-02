# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/ablation_noaugmentation/exp01_random8192_bs4_lr2e4_dm256_dep4_h8_ff512_do005_noaug_gpu1/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.8751 | 0.8140 | 0.9246 | 0.8650 | 0.8928 | 0.8866 | 0.7093 | 0.7126 | 0.7818 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8866 | 0.5898 | 0.5688 | 0.8101 | 0.8906 | 0.8837 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
