# Inferencia sin control de fondo — dgcnn

- checkpoint: `outputs/dgcnn/grid_pro_runner_v2_gpu1/exp06_bs8_lr2e4_k20_emb768_bg003/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.9126 | 0.8832 | 0.9530 | 0.9265 | 0.9272 | 0.9361 | 0.7515 | 0.7949 | 0.8493 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9361 | 0.7154 | 0.6995 | 0.8671 | 0.9252 | 0.9374 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
