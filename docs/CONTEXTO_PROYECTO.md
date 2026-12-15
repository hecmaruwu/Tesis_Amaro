<!-- generado por subir_resultados_github.sh el 2026-12-15 11:31 -->
# Nota de contexto del proyecto (para retomar el trabajo sin perder el hilo)

Tesis: **Estudio experimental de segmentación multiclase en nubes de puntos dentales 3D**.
Autor: Hecmar Amaro Taucare Reyes (Magíster en Ciencia de Datos, U. de Chile).
Profesor guía: Sebastián Ríos Pérez. Co-guía: Iván Sipirán Mendoza. Comisión: Lucileide Dantas.
Defensa: **17-dic-2026**. Esta nota se regenera con `subir_resultados_github.sh`; si algo contradice a un archivo de resultados, manda el archivo.

## 1. Datos y particiones (D)
- 950 arcadas superiores (Teeth3DS+), 15 clases (fondo + 14 dientes). Partición 760 / 95 / 95 (train / val / test).
- 5 particiones: `splitseed` 1, 7, 21, 42, 100. Semilla de entrenamiento 42 salvo que el nombre diga otra.
- Cada nube: 8192 puntos (también 12000 en algunas pruebas). Muestreo aleatorio o FPS. Aumentación x2 (alineada = la corregida) o sin aumentación.
- Control de fondo (cap) τ = 0.8: recorte supervisado del fondo (usa las etiquetas). Versión "natural" = sin recorte.

## 2. Modelos (D)
PointNet (exp03), PointNet-Transformer (exp13), PointNet++ (exp04), DGCNN (exp05). Carpetas: `outputs/pointnet_classic`, `pointnettransformer`, `pointnetpp`, `dgcnn`.
Nombre de corrida: `<exp>_<dataset>_trainseed42`. Carpetas de trabajo: `matriz_v2`, `seed_replicas`, `kfold5`, `aug_aligned_multisplit`.

## 3. Las tres formas de medir (D)
- **Métrica de la tesis**: F1 macro por muestra sobre los dientes, ignorando los puntos cuya etiqueta real es fondo (`f1_macro` en `test_metrics_filtered.json`).
- **Estricta** (`conBg`): igual, pero un punto de fondo predicho como diente cuenta como falso positivo.
- **Estándar**: matriz de confusión acumulada (OA, mIoU con y sin fondo).
- Estricta y estándar salen solo de `scripts_last_version/infer_test_sin_control_fondo.py` (`summary.md/json`, `per_sample_*.csv`, `per_class_*.csv`, `teeth_*.csv`).

## 4. Hallazgo del 14-dic: alcance del control de fondo (M, una semilla por celda salvo que se diga)
- El control de fondo se aplicó también al conjunto de test (≈80 % fondo en test recortado vs ≈76 % natural). La métrica de la tesis es válida para ese test recortado; no es la distribución natural.
- Brecha tesis → estricta en test recortado, 5 particiones, muestreo aleatorio con aumentación alineada: PointNet++ 0.9285 → 0.8187; DGCNN 0.9346 → 0.8159; PointNet 0.9154 → 0.7826; PN-Transformer 0.8875 → 0.7410.
- Mismo ejercicio en test natural: PointNet++ 0.9078 → 0.8084; DGCNN 0.9073 → 0.7500; PointNet 0.8850 → 0.7206; PN-Transformer 0.8702 → 0.7187.
- Entrenar con control y evaluar sin control, partición 42, sin aumentación: PointNet 0.900 → 0.672; PointNet++ (reentrenado con puntos barajados) 0.9244 → 0.6724. La causa no está aislada (hay hipótesis, ninguna probada).
- Entrenar y evaluar ambos en natural cuesta 0.017 a 0.030 respecto de recortado/recortado.
- PointNet++ es sensible al orden de los puntos: el checkpoint entrenado con puntos ordenados da 0.9280 con test ordenado y 0.5574 con test barajado; el reentrenado con puntos barajados da 0.9244 barajado y 0.8739 ordenado.
- Pendiente: tabla 2x2 (entrenar recortado/natural x probar recortado/natural) para los 4 modelos x 5 particiones, solo inferencia, sin reentrenar.

## 5. Cola de entrenamiento (D)
Dos colas (una por GPU) bajo `tmux`, con tope `STOP_AT=2026-12-16 12:00`. Estados por ítem: HECHO, FALTA, SIN_DATASET, EN_CONSTRUCCION, INCOMPLETO_PREVIO, SIN_CHECKPOINT. Una corrida interrumpida no se reanuda: su carpeta se mueve (`mv`), nunca se borra. Copia del script en `ops_servidor/` si estaba disponible al subir.
Plan al 14-dic 01:26 (M): 189 ítems = 49 hechos + 2 corriendo + 135 sin empezar + 3 sin dataset (FPS 8 natural con aumentación, partición 1). No alcanzan antes del tope (I): k-fold DGCNN, FPS 8192 con control sin aumentación (DGCNN y PointNet++), FPS natural sin aumentación, FPS natural con aumentación PointNet++.

## 6. Cómo extraer las métricas desde este repo
- Tesis: `python scripts_last_version/compute_metrics_summary_v4.py --base_dir <carpeta> --pattern "splitseed*_trainseed42" --mode test_filtered_json --out_csv <salida>.csv`.
- Estricta/estándar: leer `summary.json` y `per_sample_*.csv` de cada carpeta de inferencia.
- Convención de cifras: reportar media ± desviación estándar sobre 5 particiones; diferencias pareadas por partición.

## 7. Reglas de trabajo acordadas
- No borrar ni sobrescribir resultados: respaldar con `mv`. No subir datos, pesos ni gráficos pesados.
- No lanzar un segundo constructor sobre el mismo dataset; no tocar un script que está corriendo.
- Marcar cada afirmación como (M) medido, (D) documentado, (I) inferido o (propuesta).
- Respuestas en español, un bloque de comandos a la vez, sin jerga sin explicar.

## 8. Dónde está cada cosa
- `outputs/<modelo>/<carpeta>/<corrida>/`: `run_meta.json`, `test_metrics_filtered.json`, `test_metrics.json`, `metrics_epoch.csv`, `history*.json*`.
- `outputs/inference_sin_cap/...`: inferencias (métricas estricta y estándar).
- `data/Teeth_3ds/fixed_split/...`: solo la trazabilidad liviana (`index_*.csv`, `meta.json`).
- `scripts_last_version/`: scripts vigentes. `ops_servidor/`: cola maestra, planes y fotos del estado (`estado_*.md`).
- `inferencia_cruzada/`, `inventario_*`: resultados e inventarios anteriores al 2-dic.
