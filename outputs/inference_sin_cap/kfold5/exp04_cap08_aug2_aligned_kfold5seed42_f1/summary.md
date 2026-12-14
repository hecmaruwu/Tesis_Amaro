# Inferencia sin control de fondo — pointnetpp

- checkpoint: `outputs/pointnetpp/kfold5/exp04_cap08_aug2_aligned_kfold5seed42_f1/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 180 | 0.9488 | 0.9214 | 0.9657 | 0.9361 | 0.9563 | 0.9391 | 0.7487 | 0.8283 | 0.8520 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9391 | 0.7435 | 0.7299 | 0.9195 | 0.9541 | 0.9339 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
