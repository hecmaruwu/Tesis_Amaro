# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/aug_aligned_multisplit/exp13_cap08_aug2_aligned_splitseed7/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 92 | 0.8667 | 0.8123 | 0.9204 | 0.8628 | 0.8799 | 0.8929 | 0.7195 | 0.7195 | 0.7843 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8929 | 0.5959 | 0.5746 | 0.7959 | 0.8818 | 0.8934 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
