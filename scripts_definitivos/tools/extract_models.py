#!/usr/bin/env python3
"""
Genera model_*.py copiando TEXTUALMENTE las definiciones (clases/funciones) desde los scripts patch_v2.
Así la arquitectura es literalmente la misma (pruebas: tests/test_models_verbatim.py compara el AST).

  python tools/extract_models.py --src ../scripts_last_version --out .
"""
import argparse
import ast
from pathlib import Path

SPECS = {
    "model_pointnet.py": ("pointnet_classic_final_v8_patch_v2.py", ["STN3d", "PointNetSeg"]),
    "model_pointnetpp.py": ("pointnetpp_classic_final_v1_patch_v2.py",
                            ["square_distance", "index_points", "farthest_point_sample", "query_ball_point",
                             "sample_and_group", "sample_and_group_all", "three_nn", "three_interpolate",
                             "SharedMLP2d", "SharedMLP1d", "PointNetSetAbstraction", "PointNetFeaturePropagation",
                             "PointNetPP_Seg"]),
    "model_dgcnn.py": ("train_dgcnn_classic_only_fixed_v9_patch_v2.py",
                       ["knn", "get_graph_feature", "EdgeConvBlock", "DGCNN_Seg"]),
    "model_pointnettransformer.py": ("pointnettransformer_classic_final_v5_patch_v2.py",
                                     ["_as_fp32", "knn_indices_chunked", "index_points", "farthest_point_sample_stub",
                                      "PointMLPEmbed", "PositionalEncodingMLP", "TransformerBlock",
                                      "PointNetTransformerSegFast"]),
}

HEADER = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
{fname}  --  ARQUITECTURA SIN CAMBIOS.

Las definiciones de abajo están copiadas textualmente de {src}
(líneas indicadas en cada bloque). No editar a mano: regenerar con tools/extract_models.py.
tests/test_models_verbatim.py comprueba que el AST de cada definición es idéntico al original.
"""
import math
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

'''


def extract(src_path: Path, names):
    text = src_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    tree = ast.parse(text)
    by_name = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            by_name[n.name] = n
    blocks = []
    for nm in names:
        n = by_name[nm]
        start = min([n.lineno] + [d.lineno for d in n.decorator_list])
        blocks.append((nm, start, n.end_lineno, "\n".join(lines[start - 1:n.end_lineno])))
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../scripts_last_version")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    for fname, (srcname, names) in SPECS.items():
        blocks = extract(Path(a.src) / srcname, names)
        body = HEADER.format(fname=fname, src=srcname)
        for nm, s, e, code in blocks:
            body += f"\n# ---- {nm}  ({srcname}:{s}-{e})\n{code}\n\n"
        (Path(a.out) / fname).write_text(body.rstrip() + "\n", encoding="utf-8")
        print(f"[OK] {fname}: {', '.join(names)}")


if __name__ == "__main__":
    main()
