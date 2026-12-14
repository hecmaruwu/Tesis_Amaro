# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/kfold5/exp13_cap08_aug2_aligned_kfold5seed42_f3/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 174 | 0.8801 | 0.8257 | 0.9208 | 0.8625 | 0.8929 | 0.8945 | 0.7190 | 0.7244 | 0.7792 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8945 | 0.6051 | 0.5846 | 0.8152 | 0.8913 | 0.8915 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
