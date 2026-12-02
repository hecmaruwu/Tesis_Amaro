# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/ablation_noaugmentation/exp01_random8192_bs4_lr2e4_dm256_dep4_h8_ff512_do005_noaug_gpu1/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.8621 | 0.7985 | 0.9215 | 0.8627 | 0.8792 | 0.8841 | 0.7108 | 0.7009 | 0.7762 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8841 | 0.5796 | 0.5579 | 0.7919 | 0.8775 | 0.8825 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
