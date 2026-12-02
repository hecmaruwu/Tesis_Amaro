# Inferencia sin control de fondo — pntransformer

- checkpoint: `outputs/pointnettransformer/natural_check/exp13_natural_noaug/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.8777 | 0.8218 | 0.9292 | 0.8714 | 0.8945 | 0.8860 | 0.6697 | 0.7298 | 0.8130 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
