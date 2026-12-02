# Inferencia sin control de fondo — pointnetpp

- checkpoint: `outputs/pointnetpp/stability_real_splits_v1/exp04_best_config/splitseed100_trainseed42/best.pt`
- N = 8192, semillas de submuestreo: [42]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_val | 1 | 10 | 0.9677 | 0.9446 | 0.9773 | 0.9561 | 0.9752 | 0.9529 | 0.7583 | 0.8660 | 0.8836 |
| merged_cap0.8 | 1 | 10 | 0.9721 | 0.9468 | 0.9731 | 0.9484 | 0.9717 | 0.9511 | 0.7573 | 0.8562 | 0.8747 |
| merged_nocap | 1 | 10 | 0.5457 | 0.5090 | 0.5834 | 0.5679 | 0.5286 | 0.8123 | 0.8936 | 0.4976 | 0.5265 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.

## Diferencias pareadas (misma muestra, misma semilla)

| comparación | métrica | n pares | diferencia media | IC95% bootstrap | Wilcoxon p |
|---|---|---|---|---|---|
| nocap - cap0.8 (seed 42) | f1_macro | 10 | -0.4264 | [-0.6847, -0.1795] | 0.001953 |
| nocap - cap0.8 (seed 42) | d21_f1 | 10 | -0.3897 | [-0.6779, -0.1048] | 0.01367 |
| nocap - cap0.8 (seed 42) | d21_iou | 10 | -0.3805 | [-0.6578, -0.1090] | 0.01367 |
| nocap - cap0.8 (seed 42) | acc_all | 10 | -0.1388 | [-0.2479, -0.0454] | 0.001953 |