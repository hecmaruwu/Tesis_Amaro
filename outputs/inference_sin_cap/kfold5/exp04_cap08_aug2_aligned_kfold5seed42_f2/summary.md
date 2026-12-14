# Inferencia sin control de fondo — pointnetpp

- checkpoint: `outputs/pointnetpp/kfold5/exp04_cap08_aug2_aligned_kfold5seed42_f2/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 182 | 0.9436 | 0.9171 | 0.9618 | 0.9320 | 0.9488 | 0.9402 | 0.7524 | 0.8316 | 0.8596 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9402 | 0.7445 | 0.7309 | 0.9106 | 0.9468 | 0.9359 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
