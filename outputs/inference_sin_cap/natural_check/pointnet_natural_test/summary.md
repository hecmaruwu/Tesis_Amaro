# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/natural_check/exp03_natural_noaug_v2/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.8539 | 0.7976 | 0.9268 | 0.8868 | 0.8698 | 0.8549 | 0.6576 | 0.6849 | 0.7666 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
