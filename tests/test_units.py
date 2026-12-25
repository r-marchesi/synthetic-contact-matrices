"""Unit tests (no pytest in the container: run `python tests/test_units.py`; also pytest-compatible)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from contactgen import codec as codec_mod, config, data, metrics, paths, splits as splits_mod, synthpop  # noqa: E402

HAVE_DATA = os.path.exists(paths.RESPONDENTS_CSV)


def _real_side(ids, cd):
    resp, cont = data.load_respondents(), data.load_contacts()
    recs = codec_mod.encode_records(cd, resp, cont, ids)
    st = metrics.strata(pd.DataFrame([r["demos"] for r in recs]))
    parsed = codec_mod.parse_frame(cd, [r["part_id"] for r in recs], [r["completion"] for r in recs])
    return st, parsed, recs


def test_codec_roundtrip_all_diaries():
    """Every real diary survives encode -> parse with the right number of contacts."""
    if not HAVE_DATA:
        return
    resp, cont = data.load_respondents(), data.load_contacts()
    for v in ("v07", "v08"):
        cd = codec_mod.get(v)
        recs = codec_mod.encode_records(cd, resp, cont, resp["part_id"].tolist())
        parsed = codec_mod.parse_frame(cd, [r["part_id"] for r in recs], [r["completion"] for r in recs])
        assert parsed["valid_syntax"].all()
        n = parsed[~parsed["is_zero_contact"]].groupby("part_id").size().reindex(resp["part_id"]).fillna(0).astype(int)
        assert (n.values == resp["n_contacts"].values).all(), v


def test_v08_prompt_has_household_composition():
    cd = codec_mod.get("v08")
    d = cd.demos({"part_id": "1", "age": 40, "gender": "F", "hh_size": 4, "hh_0_17": 2, "hh_65p": 0,
                  "occupation": "Employed", "presence_work": "In-person work", "education": "Upper Secondary",
                  "income": 5.0, "region": "South"})
    p = cd.prompt(d)
    assert "Household members aged 0-17: 2" in p and "Household members aged 65+: 0" in p
    assert "School Attendance: Not applicable" in p and "2500€-2999€" in p


def test_parser_survives_runon_line():
    cd = codec_mod.get("v07")
    junk = "[PLAN]\nTotal: 1 | Cohabitants: 0 | Non-cohabitants: 1 | Home: 1 | Work: 0 | School: 0 | Leisure: 0 | Transport: 0 | Other: 0\n[CONTACTS]\n- Location: Home | " + "Relationship: x | " * 400
    rows = cd.parse("1", junk)
    assert rows[0]["valid_syntax"] is False


def test_identical_sides_score_zero():
    if not HAVE_DATA:
        return
    sp = splits_mod.load_splits()
    st, parsed, _ = _real_side(sp["test"][:300], codec_mod.get("v07"))
    a, b = metrics.Side(st, parsed), metrics.Side(st, parsed)
    h, _ = metrics.headline(a, b)
    assert h["wsmad"] == 0 and h["mae_total"] == 0 and h["volume_tvd"] == 0 and abs(h["r0_ratio"] - 1) < 1e-12


def test_k_duplicates_equal_single():
    """Pooling K identical copies of a diary set must give exactly the K=1 metrics."""
    if not HAVE_DATA:
        return
    sp = splits_mod.load_splits()
    st, parsed, _ = _real_side(sp["test"][:300], codec_mod.get("v07"))
    st2, gen_parsed, _ = _real_side(sp["dev"][:300], codec_mod.get("v07"))
    gen_parsed = gen_parsed.copy()
    gen_parsed["part_id"] = gen_parsed["part_id"].map(dict(zip(st2["part_id"], st["part_id"])))  # fake pairing
    real = metrics.Side(st, parsed)
    one = metrics.headline(real, metrics.Side(st, gen_parsed))[0]
    k3 = pd.concat([gen_parsed.assign(sample_idx=k) for k in range(3)])
    three = metrics.headline(real, metrics.Side(st, k3))[0]
    for m in ("wsmad", "mae_total", "mae_home", "r0_ratio", "volume_tvd", "mean_vol_gen", "varmean_gen"):
        assert abs(one[m] - three[m]) < 1e-12, m


def test_bootstrap_unit_weights_match_point():
    if not HAVE_DATA:
        return
    sp = splits_mod.load_splits()
    st, parsed, _ = _real_side(sp["test"][:200], codec_mod.get("v07"))
    s = metrics.Side(st, parsed)
    a = metrics.headline(s, s)[0]
    b = metrics.headline(s, s, np.ones(s.n), np.ones(s.n))[0]
    assert all(abs(a[k] - b[k]) < 1e-12 for k in a if isinstance(a[k], float) and not np.isnan(a[k]))


def test_splits_disjoint_nested_fixed():
    if not HAVE_DATA:
        return
    sp = splits_mod.load_splits()
    test, dev, pool = set(sp["test"]), set(sp["dev"]), set(sp["pool"])
    assert not (test & dev) and not (test & pool) and not (dev & pool)
    sizes = [set(sp["rq1"][k]) for k in ("p100", "p80", "p50", "p30", "p10")]
    assert sizes[0] == pool and all(b < a for a, b in zip(sizes, sizes[1:]))
    for g in sp["rq3"].values():
        lv = g["levels"]
        assert len({len(v) for v in lv.values()}) == 1
        assert all(set(v) <= pool for v in lv.values())


def test_synthpop_consistency():
    if not HAVE_DATA:
        return
    resp = data.load_respondents()
    sp = splits_mod.load_splits()
    src = resp[resp["part_id"].isin(set(sp["test"]))]
    syn = synthpop.generate(src, 500, seed=1)
    assert len(syn) == 500 and syn["part_id"].is_unique
    assert (syn["hh_0_17"] + syn["hh_65p"] <= syn["hh_size"]).all()
    assert (syn.loc[syn["age"] < 18, "hh_0_17"] >= 1).all()
    assert abs(syn["age"].mean() - src["age"].mean()) < 3


def test_config_inheritance():
    cfg = config.load(os.path.join(paths.CONFIGS_DIR, "exp08", "rq3", "exp08_rq3_age70p_llm_f10_s42.yaml"))
    assert cfg["name"] == "exp08_rq3_age70p_llm_f10_s42"
    assert cfg["data"]["train"] == "rq3/age70p/f10" and cfg["data"]["codec"] == "v08"
    assert "synth" not in cfg["populations"] and "group_test" in cfg["populations"]
    assert cfg["model"]["base"] == "google/gemma-2-9b-it"


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL", name, type(e).__name__, e)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
