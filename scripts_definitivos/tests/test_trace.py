import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pytest
import dental_trace as dt


def rows(n, prefix="P"):
    return [{"row_i": str(i), "sample_name": f"{prefix}{i:03d}", "patient_id": f"{prefix}{i:03d}", "jaw": "upper"} for i in range(n)]


def test_write_read_validate_roundtrip(tmp_path):
    r = rows(5)
    dt.write_index(dt.index_path(tmp_path, "val"), r, dt.FIRST_COLS)
    got = dt.load_index_strict(tmp_path, "val", 5)
    assert [x["sample_name"] for x in got] == [x["sample_name"] for x in r]
    assert list(got[0].keys())[:3] == ["row_i", "sample_name", "patient_id"]


def test_rejects_old_merged_idx_index(tmp_path):
    """El index del merged antiguo trae `idx` global y NO row_i: debe rechazarse con mensaje claro."""
    old = [{"idx": str(700 + i), "sample_name": f"P{i}", "jaw": "upper", "path": "x"} for i in range(4)]
    dt.write_index(dt.index_path(tmp_path, "test"), old, ["idx"])
    with pytest.raises(dt.TraceabilityError) as e:
        dt.load_index_strict(tmp_path, "test", 4)
    assert "row_i" in str(e.value) and "idx" in str(e.value)


def test_rejects_length_mismatch_order_and_empty_names(tmp_path):
    dt.write_index(dt.index_path(tmp_path, "train"), rows(5), dt.FIRST_COLS)
    with pytest.raises(dt.TraceabilityError):
        dt.load_index_strict(tmp_path, "train", 6)
    bad = rows(4); bad[1], bad[2] = bad[2], bad[1]
    with pytest.raises(dt.TraceabilityError):
        dt.validate_index(bad, 4, "train")
    bad = rows(3); bad[1]["sample_name"] = " "
    with pytest.raises(dt.TraceabilityError):
        dt.validate_index(bad, 3, "train")
    with pytest.raises(dt.TraceabilityError):
        dt.load_index_strict(tmp_path, "val", 3)                   # no existe: NO se busca en otras carpetas


def test_no_search_in_parent_dirs(tmp_path):
    dt.write_index(dt.index_path(tmp_path, "test"), rows(3), dt.FIRST_COLS)
    sub = tmp_path / "fixed_split"; sub.mkdir()
    with pytest.raises(dt.TraceabilityError):
        dt.load_index_strict(sub, "test", 3)


def test_expand_train_index_order_and_fields():
    base = rows(4)
    ex = dt.expand_train_index(base, 2, "train")
    assert len(ex) == 12 and [int(r["row_i"]) for r in ex] == list(range(12))
    assert [r["aug_id"] for r in ex] == ["0"] * 4 + ["1"] * 4 + ["2"] * 4
    assert [r["base_row"] for r in ex] == ["0", "1", "2", "3"] * 3
    assert all(r["augmented"] == ("0" if r["aug_id"] == "0" else "1") for r in ex)
    assert ex[9]["sample_name"] == base[1]["sample_name"]
    dt.validate_index(ex, 12, "train")
    assert base[0].get("aug_id") is None                           # no muta la entrada


def test_leak_check_and_fingerprint():
    tr = dt.expand_train_index(rows(3, "A"), 2); va = dt.eval_index(rows(2, "B"), "val"); te = dt.eval_index(rows(2, "C"), "test")
    assert set(dt.check_no_patient_leak({"train": tr, "val": va, "test": te}).values()) == {0}
    te2 = dt.eval_index(rows(2, "A"), "test")
    assert dt.check_no_patient_leak({"train": tr, "test": te2})["train&test"] == 2
    assert dt.fingerprint(tr) != dt.fingerprint(va)
    assert dt.fingerprint(tr) == dt.fingerprint(list(tr))


def test_unnamed_columns_dropped(tmp_path):
    p = dt.index_path(tmp_path, "val")
    p.write_text("Unnamed: 0,row_i,sample_name\n0,0,A\n1,1,B\n")
    r = dt.read_index(p)
    assert list(r[0].keys()) == ["row_i", "sample_name"]
