# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/kfold5/exp13_cap08_aug2_aligned_kfold5seed42_f2/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 182 | 0.9012 | 0.8483 | 0.9310 | 0.8776 | 0.9132 | 0.8995 | 0.7184 | 0.7429 | 0.7880 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.8995 | 0.6236 | 0.6043 | 0.8423 | 0.9094 | 0.8945 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
