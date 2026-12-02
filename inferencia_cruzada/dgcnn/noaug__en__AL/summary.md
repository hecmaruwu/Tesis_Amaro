# Inferencia sin control de fondo — dgcnn

- checkpoint: `outputs/dgcnn/ablation_noaugmentation/exp01_random8192_bs8_lr2e4_k20_emb768_bg003_noaug_gpu1/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.9212 | 0.8970 | 0.9603 | 0.9384 | 0.9352 | 0.9330 | 0.7465 | 0.7886 | 0.8606 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9330 | 0.7115 | 0.6957 | 0.8815 | 0.9340 | 0.9318 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
