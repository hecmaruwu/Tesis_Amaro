# Inferencia sin control de fondo — pointnetpp

- checkpoint: `outputs/pointnetpp/pointnetpp_real_splits_FPS_v2/exp04_best_config/splitseed21_trainseed42/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 88 | 0.9242 | 0.8992 | 0.9601 | 0.9330 | 0.9379 | 0.9171 | 0.7301 | 0.7751 | 0.8174 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9171 | 0.6762 | 0.6594 | 0.8874 | 0.9358 | 0.9112 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
