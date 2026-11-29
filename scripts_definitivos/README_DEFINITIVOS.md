# scripts_definitivos — pipeline final (etapa 2 → 3 → entrenamiento → inferencia)

Tesis: «Estudio experimental de segmentación multiclase en nubes de puntos dentales 3D» (PointNet, PointNet++, DGCNN, PN-Transformer).
Todo está pensado para pegarse en `~/Tesis_Amaro/scripts_definitivos/` y ejecutarse desde ahí.

## -1. Tu entorno (conda `enviroment`)

Versiones verificadas con tu `pip freeze` del 27-nov (14:11) y tu salida de `python -c`: Python 3.10.19, torch 2.8.0+cu128 (CUDA disponible), numpy 1.26.4 (cargado desde `~/np1264`), scipy 1.11.4, matplotlib 3.10.7, tqdm 4.67.1, pytest 8.4.2. (El archivo `req_actual_env.txt` del repo está desactualizado: dice scipy 1.15.3; `env_backup/enviroment.yml` y `requirements_exact.txt` sí calzan con lo real.)
- **numpy mezclado:** en tu máquina hay que anteponer `PYTHONPATH=~/np1264` a TODOS los comandos de este README (`PYTHONPATH=~/np1264 python ...`), igual que haces hoy. Sin eso puede romper al importar numpy.
- Los scripts solo usan numpy, torch, matplotlib, tqdm (solo `sampling_core_v3safe.py`) y scipy (opcional: si falta, la auditoría usa un camino en numpy puro). No hace falta instalar nada.
- Las pruebas automáticas se escribieron y corrieron con Python 3.13 / numpy 2.5 / scipy 1.18 / matplotlib 3.11, NO con las versiones de tu entorno (revisé a mano que el código no use nada posterior a scipy 1.11 / numpy 1.26 / matplotlib 3.10: solo `scipy.spatial.cKDTree(...).query(k=2)`). Por eso el primer paso es correr `smoke_test_torch.py` y `pytest` dentro de tu entorno (sección 0).
- `pytest` 8.4.2 sí está en tu lista de paquetes (solo se usa para `tests/`).

## 0. Antes de nada (2 minutos)

```bash
cd ~/Tesis_Amaro/scripts_definitivos
PYTHONPATH=~/np1264 python smoke_test_torch.py   # prueba la capa torch con datos sintéticos (GPU si hay; ~2-6 min)
PYTHONPATH=~/np1264 python smoke_test_torch.py --device cpu --models pointnet   # versión mínima si la GPU está ocupada
```
Debe terminar con `RESULTADO: TODO OK`. Si algo dice FAIL, pégame la tabla final completa.
La capa torch (`dental_torch.py`, forward/backward de los modelos) **no se pudo ejecutar** donde se escribió el código (sin torch);
esta prueba es lo que cierra esa brecha. Hasta que no pase, trata los entrenamientos nuevos como «sin verificar».

## 1. Qué hay en la carpeta

| Archivo | Para qué |
|---|---|
| `02_build_merged.py` | Etapa 2. Empaqueta las nubes preprocesadas (200k pts) en `merged_*` con `index_*.csv` (con `row_i`). |
| `03_build_fixed_split.py` | Etapa 3. fixed_split de N puntos, cap de fondo, aumentación ALINEADA, muestreo puro o MIXTO, index completo. |
| `04_attach_index_to_existing_fixed_split.py` | Solo para fixed_split YA construidos: les agrega el index y audita la alineación. |
| `05_check_fixed_split.py` | Auditoría previa al entrenamiento (sin torch; código de salida 0/1). |
| `train_pointnet.py`, `train_pointnetpp.py`, `train_dgcnn.py`, `train_pointnettransformer.py` | Un script por arquitectura (misma arquitectura que `patch_v2`). |
| `infer_checkpoint.py` | Inferencia/evaluación de un `best.pt` sobre cualquier dataset con index. Reemplaza a `infer_test_sin_control_fondo.py`. |
| `compare_curves.py` | Curvas comparables de varias corridas (mismas métricas, mismo eje, mejor época marcada). |
| `smoke_test_torch.py` | Prueba rápida en tu servidor (ver sección 0). |
| `dental_*.py`, `model_*.py`, `sampling_core_v3safe.py` | Módulos compartidos. `sampling_core_v3safe.py` es copia byte a byte de `augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py`; los `model_*.py` son las clases de `patch_v2` sin cambios. |
| `cualitativo/` | Copia sin modificar de los scripts v17 de figuras (NO probados aquí). |
| `tests/` | 88 pruebas automáticas (`PYTHONPATH=~/np1264 python -m pytest tests -q`, ~2 min). |

## 2. Cadena de trazabilidad (cómo se quita `make_fixed_np_split`)

Ya no hay un paso aparte para «recuperar nombres». El index nace en la etapa 2 y viaja con los datos:

1. `02_build_merged.py` escribe `index_{train,val,test}.csv` con `row_i` (0..n-1, mismo orden que los `.npz`), `sample_name`, `patient_id`, `jaw`, `path`, `n_points`, `has_labels`, `idx` (global, solo informativo).
2. `03_build_fixed_split.py` lee ese index y escribe el suyo: `row_i, sample_name, patient_id, jaw, base_row, aug_id, augmented, source_split, source_row, sampling_method, merged_idx, n_points_src`. Orden de train: originales, luego copia aug1, luego aug2…
3. Los `train_*.py` y `infer_checkpoint.py` **exigen** el index y lo validan (row_i 0..n-1, largo igual al del `.npz`). No buscan en carpetas padre ni en `merged_*`. `--allow_no_index` existe pero no se recomienda.

Si ya tienes fixed_split viejos: `04_attach_index_to_existing_fixed_split.py` (con `--audit_only` para solo auditar).

## 3. Etapas 2 y 3

```bash
# Etapa 2 (misma semilla/ratios de la tesis -> arreglos X/Y idénticos al script original)
python 02_build_merged.py --in_root processed_struct_safe --out_dir merged_200k --n_points 200000 \
    --jaws upper --seed 42 --ratios 0.8 0.1 0.1 --expect_classes 15

# Etapa 3, configuración de la tesis (random, cap de fondo 0.8, aug x2) pero con aumentación alineada e index
python 03_build_fixed_split.py --dataset_dir merged_200k --out_dir fixed_split/8192/random_aug2_ALIGNED \
    --N 8192 --sampling_method random --cap_bg 0.8 --use_augmentation --augment_times 2 --seed 42

# Natural (sin cap de fondo, sin aumentación)
python 03_build_fixed_split.py --dataset_dir merged_200k --out_dir fixed_split/8192/random_NATURAL \
    --N 8192 --sampling_method random --seed 42

# Muestreo MIXTO por puntos: dentro de cada muestra 60 % de los puntos por FPS y 40 % cerca de fronteras de etiquetas
python 03_build_fixed_split.py --dataset_dir merged_200k --out_dir fixed_split/8192/mixto_fps60_bnd40 \
    --N 8192 --sampling_method mixed_points --mix_spec "fps:0.6,boundary_labels:0.4" --cap_bg 0.8 \
    --use_augmentation --augment_times 2 --use_safe_resume --seed 42

# Muestreo MIXTO por muestras (cada muestra con UN método, cuotas exactas) y val/test con un método fijo
python 03_build_fixed_split.py --dataset_dir merged_200k --out_dir fixed_split/8192/mixto_muestras \
    --N 8192 --sampling_method mixed_samples --mix_spec "random:0.25,fps:0.25,fps_curvature:0.25,boundary_labels:0.25" \
    --eval_sampling_method random --seed 42

# Auditoría antes de entrenar (código de salida 1 si algo falla)
python 05_check_fixed_split.py --data_dir fixed_split/8192/random_aug2_ALIGNED --d21 8
```
Al terminar, la etapa 3 verifica sola: index vs arreglos, coherencia punto-etiqueta de originales vs aumentadas (≈0.95 alineado, ≈0.23 desalineado), y recomputa filas al azar desde el merged.
`--use_safe_resume` guarda una huella de la configuración en el cache: si cambias parámetros y no pasas `--overwrite_resume_cache`, se detiene en vez de reutilizar muestras viejas.
`--cleanup_resume_cache` ahora sí borra el cache al terminar.

## 4. Entrenamiento (los defaults ya son los de la tesis)

```bash
D=fixed_split/8192/random_aug2_ALIGNED
python train_pointnet.py            --data_dir $D --out_dir outputs/def/pointnet/exp01     --do_infer
python train_pointnetpp.py          --data_dir $D --out_dir outputs/def/pointnetpp/exp01   --do_infer
python train_dgcnn.py               --data_dir $D --out_dir outputs/def/dgcnn/exp01        --do_infer
python train_pointnettransformer.py --data_dir $D --out_dir outputs/def/transformer/exp01  --do_infer
```
Defaults: bg_weight 0.03, d21_internal 8, vecinos `d11:1,d22:9`, 120 épocas, wd 1e-4, grad_clip 1.0, coseno eta_min 1e-6.
PointNet bs16 lr3e-4 Adam, AMP (config de tu corrida FPS 8192: `exp03_bs16_lr3e4_do05_bg003_amp`); PointNet++ bs8 lr3e-4 Adam (sa1 1024/0.1/32, sa2 256/0.2/32, sa3 64/0.4/32); DGCNN bs8 lr2e-4 AdamW k20 emb768, sin AMP; Transformer bs4 lr2e-4 AdamW AMP, dropout 0.05, pos_mlp y norm_first ACTIVOS (desactivar con `--no_pos_mlp --no_norm_first`).
Tus comandos antiguos (`run_tanda_modelos_gpu1.sh`, con `--num_workers`, `--neighbor_eval_split`, `--use_pos_mlp --norm_first`, `--normalize`…) siguen funcionando: esas opciones se aceptan y se ignoran. Un typo en cualquier otra opción sigue siendo error.

**AMP:** el default de cada modelo es el de tus corridas (según sus `run_meta.json`): PointNet y Transformer CON AMP; PointNet++ y DGCNN SIN AMP. `--use_amp` lo fuerza y `--no_amp` lo apaga. En **PointNet++ `--use_amp` se ignora** (aviso `[AMP]` en el log y `amp_forced_off` en `run_meta.json`): el smoke test del 27-nov mostró pérdida NaN desde el primer batch con AMP (probable causa: `three_nn` calcula `1/dist` con la distancia en fp16, donde `clamp(min=1e-10)` queda en 0 para los puntos que coinciden con un centroide). Tu corrida de la tesis tampoco usó AMP en PointNet++.
**Pérdida NaN:** si más del 5 % de los batches de una época dan pérdida NaN/inf, o la pérdida de validación no es finita, el entrenamiento se detiene con el mensaje `[NaN]` SIN guardar `best.pt`/`last.pt` de esa época (antes seguía entrenando y guardaba un `best.pt` inútil).

Opciones nuevas útiles: `--resume` (continúa desde `last.pt` si la configuración es idéntica), `--early_stop_patience N`, `--select_metric d21_f1` (métrica de val por muestra que elige `best.pt`), `--train_eval_n 64` (curva de train en modo eval), `--eval_batch_size`, `--dry_run` (solo valida datos/index/alineación/configuración), `--infer_only`, `--infer_rows 3,17,40`, `--index_csv`.

Salidas por corrida: `history.json` (se reescribe cada época), `metrics_epoch.csv`, curvas `*.png`, `best.pt` (clave `"model"`, compatible con los antiguos), `last.pt`, `run_meta.json`, `{val,test}_metrics_filtered.json` (las claves de siempre), `{val,test}_report.json` (tesis / sin filtro / con fondo / estándar / por clase / IC95 bootstrap), `{val,test}_per_sample.csv` (con nombres reales), `inference/` (npy, png, `inference_manifest.csv`).

## 5. Inferencia y comparación

```bash
# El mismo checkpoint evaluado en el test natural (reemplaza a infer_test_sin_control_fondo.py)
python infer_checkpoint.py --run_dir outputs/def/dgcnn/exp01 --data_dir fixed_split/8192/random_NATURAL --split test --max_examples 100
# Checkpoints antiguos (patch_v2): si no usaste los valores de la tesis, pasa los flags de arquitectura
python infer_checkpoint.py --model dgcnn --ckpt outputs/dgcnn/exp06/best.pt --data_dir $D --emb_dims 768 --split test

# Curvas comparables de varias corridas
python compare_curves.py --runs pointnet=outputs/def/pointnet/exp01 pointnetpp=outputs/def/pointnetpp/exp01 \
    dgcnn=outputs/def/dgcnn/exp01 transformer=outputs/def/transformer/exp01 --out_dir outputs/def/comparacion
```

## 6. Qué cambió respecto a los scripts antiguos (leer antes de comparar números)

- **Métricas por muestra** (no promediadas por batch): ya no dependen del tamaño del batch (16/8/8/4 en los antiguos). Misma definición de tesis: macro F1/IoU y d21 con `gt != fondo` enmascarado; las muestras solo-fondo se ignoran (n_valid 89/95 en test). Variantes `*_withbg` y estándar se reportan aparte.
- **Selección del mejor epoch** por `d21_f1` por muestra en val: no es bit a bit el mismo criterio que antes, así que el «mejor epoch» y los números de corridas viejas no son idénticos a los de una corrida nueva con la misma semilla. Los números de la tesis no cambian y no hay que reentrenar nada para la defensa.
- **Pérdida de época** = media ponderada exacta (suma de pérdidas / suma de pesos), igual a `nn.CrossEntropyLoss(weight=w)` en el backward.
- **Evaluación determinista**: Transformer (randperm de tokens) y PointNet++ (inicio aleatorio del FPS) usan azar también en eval; ahora cada fila se evalúa con semilla propia, así que repetir la evaluación da lo mismo.
- **Curva `train_eval`**: train evaluado en modo eval (BatchNorm/dropout apagados), comparable con val. En los antiguos, `--train_metrics_eval` hacía un segundo forward que seguía en modo train.
- **`eval_batch_size`**: 8 en PointNet y DGCNN (forward determinista), 1 en PointNet++ y Transformer (por el azar del forward).
- **Flags legado/sin efecto**: `--num_workers`, `--infer_num_workers`, `--neighbor_eval_split`, `--neighbor_every`, `--normalize`, `--train_metrics_eval`, `--use_pos_mlp`, `--norm_first`.

### Equivalencia con lo que realmente corriste (revisado el 27-nov contra tus `run_meta.json`)
Tus experimentos FPS 8192 con aumentación (`outputs/*/ablation_sampling/`, dataset `fps_upper_only_seed42_aug2`) se entrenaron con los scripts **`patch`** (`pointnet_classic_final_v8_patch`, `pointnetpp_classic_final_v1_patch`, `train_dgcnn_classic_only_fixed_v9_patch`, `pointnettransformer_classic_final_v5_patch`), no con `patch_v2`. Por eso la comparación se hizo contra ambas familias:
| Qué | Resultado |
|---|---|
| Clases de los 4 modelos (`model_*.py`) vs scripts `patch` Y `patch_v2` | Idénticas (AST) en las 27 definiciones: 2 / 13 / 4 / 8 por modelo |
| Optimizador, scheduler, pérdida, clip, `drop_last=False`, mejor época por `d21_f1` de val | Mismos que en `patch` (Adam / Adam / AdamW / AdamW; coseno; `CrossEntropyLoss(weight)`; clip 1.0) |
| Hiperparámetros: `run_meta.json` de las 4 corridas FPS 8192 aug, de las 4 `*_best_config/splitseed1` (Tabla 6.7) y de las 4 sin aug | Los defaults actuales las reproducen sin ninguna diferencia (hay un test que lo comprueba; antes el default de PointNet era lr 2e-4 y AMP apagado: error mío, corregido) |
| Constructor FPS que usaste (`..._sampleo_FPS.py`, sin safe-resume) vs `..._SAFE_RESUME.py` vs `03_build_fixed_split.py` | Arreglos X/Y idénticos para FPS con cap 0.8 y natural, con aug y sin aug (4 casos, datos sintéticos N=512) |
Lo que NO pude comprobar: los datasets FPS reales (no están en la copia del repo que tengo; prueba en datos sintéticos), los entrenamientos FPS sin aug (no hay su `run_meta.json` en esa copia) y que `meta.json` de `fps_upper_only_seed42_aug2` diga qué script lo construyó. Para esto último, en tu servidor: `python -c "import json;print(json.load(open('data/Teeth_3ds/fixed_split/8192/fps_upper_only_seed42_aug2/meta.json')))"`.

### Defectos de los scripts antiguos que estos corrigen
1. `augmentation_and_split_paperlike_v3.py`: las etiquetas de las copias aumentadas no calzan con los puntos (solo train; val/test no se afectan).
2. Cobertura (`ensure_coverage`) resuelta después de aumentar: podía mover copias aumentadas a val/test.
3. Cache de resume sin huella de configuración (reutilizaba muestras viejas); `--cleanup_resume_cache` no hacía nada.
4. Nombres por fallback al index del merged antiguo: usa `idx` global como si fuera la fila del split → nombres equivocados en silencio.
5. Defaults trampa: bg_weight 0.10 en PointNet/PointNet++, DGCNN sin normalizar y con emb 1024, Transformer sin pos_mlp/norm_first.
6. `--train_metrics_eval` (segundo forward en modo train) y promedios por batch.
7. Una pérdida NaN no detenía nada: se seguían guardando checkpoints con pesos NaN (visto en el smoke test con PointNet++ + AMP).

## 7. Qué se probó y qué no (importante)

**Probado aquí, con datos sintéticos (88 pruebas, todas pasan):**
- Etapa 2: arreglos idénticos al script original ejecutándolo por subproceso; index con `row_i`; error si las etiquetas no calzan.
- Etapa 3: arreglos idénticos a `..._SAFE_RESUME` para 4 métodos puros, con cap_bg y aumentación; reproduce y detecta el desalineamiento del v3 original; cobertura antes de aumentar; muestreo mixto (cada fila de `mixed_samples` es idéntica a la salida del método puro; cuotas exactas; `mixed_points` con pools disjuntos); cache obsoleto detenido; index y arreglos coherentes.
- Métricas y reportes contra una implementación de referencia independiente (fuerza bruta), incluidos filtros, bootstrap y por clase.
- Historial/curvas, trazabilidad estricta (todos los errores esperados), CLI (defaults de la tesis, comandos antiguos, `--dry_run`).
- El motor de entrenamiento con un motor FALSO en numpy: ciclo completo de épocas, caída y `--resume`, early stop, selección del mejor, reportes y exportación de inferencia con nombres reales, `infer_checkpoint`.
- Las 4 clases de modelo son idénticas (AST) a las de `patch_v2`; nombres y atributos verificados con `tests/lint_names.py`.

**Primer smoke test en tu servidor (27-nov 14:53, torch 2.8.0+cu128):** 30/32 comprobaciones OK. PointNet, DGCNN y Transformer pasaron todo (forma de salida, pérdida == `CrossEntropyLoss(weight)`, eval determinista, 25 pasos bajan la pérdida, normalización numpy == torch, corrida de 2 épocas, `--resume`, inferencia con nombres). PointNet++ falló solo con AMP (pérdida NaN): por eso ahora el CLI lo desactiva y el smoke test lo prueba en fp32 más un diagnóstico (check I). Falta repetir el smoke test con la versión nueva.

**NO se pudo ejecutar aquí (no hay torch ni red):** `dental_torch.py` (pérdida, AMP, grad-clip, scheduler, checkpoints, fork_rng) y el forward/backward real de los modelos. Está escrito con las mismas llamadas torch de `patch_v2` y es muy corto, pero **la prueba real es `smoke_test_torch.py` en tu servidor**: comprueba forma de salida, pérdida == `CrossEntropyLoss(weight)`, determinismo del eval, que 25 pasos bajan la pérdida, normalización numpy == torch, una corrida de 2 épocas con todos los archivos, `--resume` e `infer_checkpoint`.
Tampoco se probaron: `cualitativo/` (v17, necesita mallas/open3d/plotly) ni nada que use tus datos reales (se probó con herraduras sintéticas de 15 clases).

## 8. Si algo falla

- `[TRAZABILIDAD] ...`: el index no corresponde al `.npz` (largo o `row_i`). Reconstrúyelo con la etapa 3 o con `04_attach_index_to_existing_fixed_split.py`.
- `[ALINEACIÓN] ... FAIL`: las copias aumentadas no calzan con sus puntos (dataset hecho con el v3 original). Reconstruir con `03_build_fixed_split.py`. `--skip_alignment_check` lo omite (no recomendado).
- `--resume` dice que la configuración cambió: se detiene a propósito; usa otra `--out_dir` o borra `last.pt`.
- Poco VRAM: baja `--batch_size` (las métricas ya no dependen de él, pero la comparación con la tesis sí cambia el entrenamiento) o `--eval_batch_size`.
