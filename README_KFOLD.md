# k-fold por paciente (propuesta del 1-dic-2026; probado solo con datos sintéticos)

Cuatro piezas nuevas. **No modifican ningún archivo existente** y no se ejecutan solas.

| Archivo | Qué hace | Dónde corre |
|---|---|---|
| `scripts_definitivos/06_make_kfold.py` | Reparte los 950 casos en k folds (por paciente; grupos opcionales de casi duplicados) y escribe un `merged_*` por fold (mismo formato que `02_build_merged.py`) | CPU, ~1–3 min por fold |
| `scripts_last_version/run_kfold.sh` | `MODE=build`: pasa cada fold por el constructor de la tesis (random, aug x2 alineada, `--ensure_coverage`). `MODE=train`: entrena y evalúa modelos x folds con los hiperparámetros y la semilla (42) de `run_multisplit_gpu1.sh` | CPU / GPU |
| `scripts_definitivos/07_aggregate_kfold.py` | Solo lectura. Tablas por fold, media ± sd, IC95 bootstrap por caso, diferencias pareadas, verificaciones | CPU, segundos |
| `scripts_definitivos/tests/test_kfold.py` | 19 pruebas sintéticas de las tres piezas | CPU |

## Diseño (propuesta) y por qué

- **Por paciente.** La unidad de reparto es el grupo: un paciente (o los casos que `--groups_csv` declare casi duplicados) nunca queda repartido entre train, val y test.
- **k=5:** 665 train / 95 val / 190 test por fold; cada caso es test exactamente una vez, así que hay 950 predicciones fuera de muestra. k=10 daría 760/95/95 (igual que las particiones actuales) pero cuesta el doble.
- **Misma receta que la tesis:** muestreo random, cap 0.8 (`BGS=cap08`) o natural (`BGS=nat`), aumentación x2 alineada, 120 épocas, `--seed 42` fijo; solo cambia el fold. Una prueba compara literalmente los comandos de entrenamiento con los de `run_multisplit_gpu1.sh`.
- **Cobertura de clases:** `06_make_kfold.py` exige que las 15 clases estén en train, val y test de cada fold. Así `--ensure_coverage` no mueve casos y el test de cada fold es exactamente el asignado (`07_aggregate_kfold.py --assignment` lo comprueba).
- **Seguridad:** nada se borra ni se sobrescribe; cada fold se escribe en una carpeta oculta `.tmp_*` y se renombra al terminar; `run_kfold.sh` comparte el cerrojo por GPU con `run_multisplit_gpu1.sh` y se niega a lanzar si la GPU ya usa más de 1500 MiB.

## Costo estimado (propuesta, no medido: 0.875 x los tiempos medidos con 760 casos de train)

| Modelo | min por fold | 5 folds |
|---|---|---|
| PointNet | ~27 | ~2.3 h |
| PN-Transformer | ~62 | ~5.2 h |
| PointNet++ | ~260 | ~21.7 h |
| DGCNN | ~370 | ~30.8 h |

Piloto (opción B): PointNet + Transformer ≈ 7.5 h de GPU, ≈ 3.8 h con dos GPU. Opción A (los cuatro modelos, solo cap 0.8) ≈ 60 h de GPU, ≈ 30 h con dos GPU.

## Orden de trabajo

1. `06_make_kfold.py --dry_run`, luego `--assignment_only`, luego sin banderas (ver `run_kfold.sh`, cabecera).
2. `MODE=build` (CPU) para los 5 folds. Primero con `DRY=1`.
3. Un solo fold de PointNet como prueba de humo (`MODELS=pointnet FOLDS=0`); el F1 de tesis debería caer en el rango de las particiones (~0.90–0.94).
4. Resto de folds y modelos.
5. `07_aggregate_kfold.py` con `--assignment` y `--out_dir` nuevo.

## Límites que conviene decir en la defensa

- Los folds comparten datos de entrenamiento (no son independientes) y con k=5 el p exacto del signo no baja de 0.0625.
- Los IC por caso describen la incertidumbre del muestreo de casos; no incluyen la varianza por semilla de entrenamiento.
- La métrica de tesis excluye casos sin diente 21 (`n_valid < n_total`); la estricta y la estándar se calculan sobre los mismos casos.
- Si el pipeline de la tesis usa `merged` con `idx` global (sin `row_i`), `06_make_kfold.py` avisa y asume el mismo orden que los `.npz`.
