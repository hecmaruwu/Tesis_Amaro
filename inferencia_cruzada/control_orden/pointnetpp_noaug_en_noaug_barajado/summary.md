# Inferencia sin control de fondo — pointnetpp

- checkpoint: `outputs/pointnetpp/ablation_noaugmentation/exp01_random8192_bs8_lr3e4_r010_020_040_ns32_noaug_gpu1/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.5574 | 0.4983 | 0.5628 | 0.5081 | 0.5145 | 0.8920 | 0.8791 | 0.5291 | 0.5407 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8920 | 0.4962 | 0.4683 | 0.4945 | 0.5438 | 0.8865 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
