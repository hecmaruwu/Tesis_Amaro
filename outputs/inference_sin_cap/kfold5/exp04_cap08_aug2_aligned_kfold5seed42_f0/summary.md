# Inferencia sin control de fondo — pointnetpp

- checkpoint: `outputs/pointnetpp/kfold5/exp04_cap08_aug2_aligned_kfold5seed42_f0/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 179 | 0.9172 | 0.8859 | 0.9632 | 0.9307 | 0.9277 | 0.9351 | 0.7507 | 0.8048 | 0.8582 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9351 | 0.7164 | 0.7007 | 0.8733 | 0.9290 | 0.9356 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
