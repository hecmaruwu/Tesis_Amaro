# Inferencia sin control de fondo — dgcnn

- checkpoint: `outputs/dgcnn/kfold5/exp05_cap08_aug2_aligned_kfold5seed42_f2/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 182 | 0.9411 | 0.9201 | 0.9724 | 0.9518 | 0.9533 | 0.9436 | 0.7542 | 0.8224 | 0.8750 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9436 | 0.7557 | 0.7425 | 0.9176 | 0.9523 | 0.9398 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
