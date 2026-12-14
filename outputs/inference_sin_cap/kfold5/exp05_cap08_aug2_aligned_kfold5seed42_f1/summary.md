# Inferencia sin control de fondo — dgcnn

- checkpoint: `outputs/dgcnn/kfold5/exp05_cap08_aug2_aligned_kfold5seed42_f1/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 180 | 0.9421 | 0.9198 | 0.9697 | 0.9465 | 0.9530 | 0.9418 | 0.7517 | 0.8169 | 0.8716 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9418 | 0.7477 | 0.7341 | 0.9130 | 0.9517 | 0.9385 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
