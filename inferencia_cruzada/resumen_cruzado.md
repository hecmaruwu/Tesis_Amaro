# Evaluación cruzada (cada checkpoint sobre los mismos puntos de test)

Lectura: dentro de una **columna** (mismo test) las diferencias son solo efecto del entrenamiento.

## dgcnn

| checkpoint | F1 macro · test de A (desalineado) | F1 macro · test de ALIGNED | F1 macro · test de noaug | F1 d21 · test de A (desalineado) | F1 d21 · test de ALIGNED | F1 d21 · test de noaug |
|---|---|---|---|---|---|---|
| sin aug | 0.9268 | 0.9212 | 0.9220 | 0.9660 | 0.9603 | 0.9580 |
| aug DESALINEADO (tesis) | 0.9126 | 0.9101 | 0.9079 | 0.9530 | 0.9508 | 0.9492 |
| aug ALINEADO (cap 0.8) | 0.9264 | 0.9320 | 0.9330 | 0.9670 | 0.9633 | 0.9667 |

Efecto del entrenamiento sobre los MISMOS puntos (aug alineado − aug desalineado), F1 macro:

- test de A (desalineado): +0.0139
- test de ALIGNED: +0.0219
- test de noaug: +0.0250
- test de A (desalineado): aug alineado − sin aug = -0.0004
- test de ALIGNED: aug alineado − sin aug = +0.0108
- test de noaug: aug alineado − sin aug = +0.0110

## pointnet

| checkpoint | F1 macro · test de A (desalineado) | F1 macro · test de ALIGNED | F1 macro · test de noaug | F1 d21 · test de A (desalineado) | F1 d21 · test de ALIGNED | F1 d21 · test de noaug |
|---|---|---|---|---|---|---|
| sin aug | 0.9018 | 0.9029 | 0.9003 | 0.9508 | 0.9512 | 0.9515 |
| aug DESALINEADO (tesis) | 0.8652 | 0.8641 | 0.8634 | 0.9371 | 0.9383 | 0.9356 |
| aug ALINEADO (cap 0.8) | 0.9131 | 0.9151 | 0.9107 | 0.9531 | 0.9538 | 0.9520 |

Efecto del entrenamiento sobre los MISMOS puntos (aug alineado − aug desalineado), F1 macro:

- test de A (desalineado): +0.0479
- test de ALIGNED: +0.0511
- test de noaug: +0.0473
- test de A (desalineado): aug alineado − sin aug = +0.0113
- test de ALIGNED: aug alineado − sin aug = +0.0122
- test de noaug: aug alineado − sin aug = +0.0104

## pointnetpp

| checkpoint | F1 macro · test de A (desalineado) | F1 macro · test de ALIGNED | F1 macro · test de noaug | F1 d21 · test de A (desalineado) | F1 d21 · test de ALIGNED | F1 d21 · test de noaug |
|---|---|---|---|---|---|---|
| sin aug | 0.5603 | 0.5417 | 0.9280 | 0.5721 | 0.5722 | 0.9623 |
| aug DESALINEADO (tesis) | 0.9231 | 0.9275 | 0.7872 | 0.9520 | 0.9588 | 0.8254 |
| aug ALINEADO (cap 0.8) | 0.9299 | 0.9318 | 0.9056 | 0.9696 | 0.9659 | 0.9556 |

Efecto del entrenamiento sobre los MISMOS puntos (aug alineado − aug desalineado), F1 macro:

- test de A (desalineado): +0.0068
- test de ALIGNED: +0.0043
- test de noaug: +0.1184
- test de A (desalineado): aug alineado − sin aug = +0.3696
- test de ALIGNED: aug alineado − sin aug = +0.3902
- test de noaug: aug alineado − sin aug = -0.0224

## pntransformer

| checkpoint | F1 macro · test de A (desalineado) | F1 macro · test de ALIGNED | F1 macro · test de noaug | F1 d21 · test de A (desalineado) | F1 d21 · test de ALIGNED | F1 d21 · test de noaug |
|---|---|---|---|---|---|---|
| sin aug | 0.8706 | 0.8751 | 0.8621 | 0.9251 | 0.9246 | 0.9215 |
| aug DESALINEADO (tesis) | 0.8363 | 0.8421 | 0.8396 | 0.9150 | 0.9121 | 0.9118 |
| aug ALINEADO (cap 0.8) | 0.8901 | 0.8959 | 0.8957 | 0.9314 | 0.9305 | 0.9350 |

Efecto del entrenamiento sobre los MISMOS puntos (aug alineado − aug desalineado), F1 macro:

- test de A (desalineado): +0.0538
- test de ALIGNED: +0.0539
- test de noaug: +0.0561
- test de A (desalineado): aug alineado − sin aug = +0.0195
- test de ALIGNED: aug alineado − sin aug = +0.0208
- test de noaug: aug alineado − sin aug = +0.0337

