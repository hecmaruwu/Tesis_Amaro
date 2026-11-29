import ast, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
LAST = ROOT.parent / "scripts_last_version"
sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "tests"))
import extract_models as em, lint_names
import pytest


def defs(path):
    t = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))
    return {n.name: ast.dump(n) for n in t.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


@pytest.mark.parametrize("fname", list(em.SPECS))
def test_model_definitions_are_ast_identical_to_patch_v2(fname):
    src, names = em.SPECS[fname]
    mine, orig = defs(ROOT / fname), defs(LAST / src)
    assert set(names) <= set(mine)
    for n in names:
        assert mine[n] == orig[n], f"{fname}:{n} difiere del original"
    assert set(mine) == set(names)                     # y no hay nada extra


@pytest.mark.parametrize("fname", list(em.SPECS))
def test_model_files_have_no_undefined_names(fname):
    assert lint_names.undefined_names(ROOT / fname) == []


def test_extraction_is_reproducible(tmp_path):
    for fname, (src, names) in em.SPECS.items():
        blocks = em.extract(LAST / src, names)
        text = (ROOT / fname).read_text(encoding="utf-8")
        for nm, s, e, code in blocks:
            assert code in text
