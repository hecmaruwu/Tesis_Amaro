#!/usr/bin/env bash
cd "$HOME/Tesis_Amaro" || exit 1
BASE="$HOME/Tesis_Amaro/case_comparisons/QUALI_CASES_V17_ALIGNED"
OUT="$HOME/Tesis_Amaro/case_comparisons/PAPER_V17_ALIGNED"
mkdir -p "$OUT"
for CASO in best_row092_VXRFUE19_upper median_row047_EUCFQ9KW_upper worst_row071_3EU06ZN9_upper; do
  mkdir -p "$OUT/$CASO"
  for M in pointnet pointnetpp dgcnn pointnettransformer; do
    T0=$(date +%s)
    echo "=== $(date +%H:%M:%S) | $CASO | $M ==="
    PYTHONUNBUFFERED=1 python run_experiments/make_paper_figure_models_selectable_v17_dental_icp_paper_final.py \
      --case_dir "$BASE/$CASO" \
      --out_png "$OUT/$CASO/${M}_paper_v17.png" \
      --out_html "$OUT/$CASO/${M}_paper_v17.html" \
      --out_individual_dir "$OUT/$CASO/individual_${M}" \
      --models $M --d21_class 8 --neighbor_teeth "d11:1,d22:9" \
      --align_mode dental_pca_icp --mesh_top_q 0.45 --icp_iter 45 --icp_max_corr 0.08 --icp_trim_q 0.85 --icp_focus foreground \
      --zoom 1.55 --zoom_focus 1.85 --elev 25 --azim -55 --dpi 520 --point_size 8.8 --mesh_alpha 0.14 \
      --plotly_mesh_opacity 0.12 --plotly_zoom 1.28 --show_classes all --force \
      && echo "[OK] $CASO $M en $(( $(date +%s) - T0 )) s" || echo "[FALLO] $CASO $M"
  done
done
echo "=== TERMINADO $(date +%H:%M:%S) ==="
