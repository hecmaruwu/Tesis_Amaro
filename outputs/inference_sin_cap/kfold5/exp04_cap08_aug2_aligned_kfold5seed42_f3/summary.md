# Inferencia sin control de fondo — pointnetpp

- checkpoint: `outputs/pointnetpp/kfold5/exp04_cap08_aug2_aligned_kfold5seed42_f3/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 174 | 0.9202 | 0.8911 | 0.9612 | 0.9274 | 0.9284 | 0.9318 | 0.7470 | 0.8015 | 0.8379 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9318 | 0.7080 | 0.6921 | 0.8744 | 0.9297 | 0.9317 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
