# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/matriz_v2/exp03_fps_upper_only_splitseed42_subseed42_aug2_N12000_trainseed42/best.pt`
- N = 12000, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.9170 | 0.8832 | 0.9539 | 0.9177 | 0.9247 | 0.9129 | 0.7301 | 0.7694 | 0.8294 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9129 | 0.6614 | 0.6438 | 0.8679 | 0.9219 | 0.9077 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
