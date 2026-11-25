"""Clean data layer: two tables built once from the raw MixIT relational files.

respondents.csv  one row per participant (all conditioning variables + extras, raw codes kept)
contacts.csv     one row per reported contact, in raw-file order (`cont_order`)

Fixes vs the legacy master_data.csv:
  * household composition (hh_size_0-17, hh_size_65+, ...) and diary day/wave are kept;
  * the distance label typo "Pyshical contact" is normalised to "Physical contact";
  * participant ids are strings everywhere.
Semantic encoding (labels shown to the LLM) is NOT done here: that is the codec's job.
"""
import os
import pandas as pd

from . import paths

RAW = {
    "p_com": "MixIT_it_participant_common.csv",
    "p_ext": "MixIT_it_participant_extra.csv",
    "h_com": "MixIT_it_household_common.csv",
    "h_ext": "MixIT_it_household_extra.csv",
    "c_com": "MixIT_it_contact_common.csv",
    "c_ext": "MixIT_it_contact_extra.csv",
    "sday": "MixIT_it_sday.csv",
}

RESPONDENT_COLS = [
    "part_id", "hh_id", "age", "gender", "hh_size", "hh_0_17", "hh_65p", "hh_70p", "hh_75p", "hh_80p",
    "presence_work", "presence_school", "education", "region", "occupation", "income",
    "vaccinated", "indirect_contacts", "dayofweek", "date", "wave", "n_contacts",
]
CONTACT_COLS = [
    "part_id", "cont_id", "cont_order", "age", "age_est_min", "age_est_max", "gender", "frequency",
    "phys_contact", "distance", "relationship", "setting", "location", "location_fine",
    "cnt_home", "cnt_work", "cnt_school", "cnt_leisure", "cnt_transport", "cnt_otherplace",
]

DISTANCE_FIX = {"Pyshical contact": "Physical contact", "Pychical contact": "Physical contact"}


def _read(key, raw_dir):
    return pd.read_csv(os.path.join(raw_dir, RAW[key]), dtype={"part_id": str, "cont_id": str, "hh_id": str})


def build_tables(raw_dir=paths.RAW_DIR):
    p = _read("p_com", raw_dir).merge(_read("p_ext", raw_dir), on="part_id", how="left")
    h = _read("h_com", raw_dir).merge(_read("h_ext", raw_dir), on="hh_id", how="left")
    p = p.merge(h, on="hh_id", how="left").merge(_read("sday", raw_dir), on="part_id", how="left")

    c = _read("c_com", raw_dir).merge(_read("c_ext", raw_dir), on="cont_id", how="left")
    c["cont_order"] = range(len(c))

    resp = pd.DataFrame({
        "part_id": p["part_id"].astype(str),
        "hh_id": p["hh_id"],
        "age": p["part_age_exact"],
        "gender": p["part_gender"],
        "hh_size": p["hh_size"],
        "hh_0_17": p["hh_size_0-17"],
        "hh_65p": p["hh_size_65+"],
        "hh_70p": p["hh_size_70+"],
        "hh_75p": p["hh_size_75+"],
        "hh_80p": p["hh_size_80+"],
        "presence_work": p["presence_work"],
        "presence_school": p["presence_school"],
        "education": p["educational_attainment"],
        "region": p["region_nuts1"],
        "occupation": p["occupation"],
        "income": p["household_monthly_net_income"],
        "vaccinated": p.get("primary_vaccination_cycle"),
        "indirect_contacts": p.get("indirect_contacts"),
        "dayofweek": p.get("dayofweek"),
        "date": pd.to_datetime(dict(year=p["year"], month=p["month"], day=p["day"]), errors="coerce").dt.strftime("%Y-%m-%d"),
        "wave": p.get("wave"),
    })
    resp["n_contacts"] = resp["part_id"].map(c.groupby("part_id").size()).fillna(0).astype(int)

    cont = pd.DataFrame({
        "part_id": c["part_id"].astype(str),
        "cont_id": c["cont_id"].astype(str),
        "cont_order": c["cont_order"],
        "age": c["cnt_age_exact"],
        "age_est_min": c["cnt_age_est_min"],
        "age_est_max": c["cnt_age_est_max"],
        "gender": c["cnt_gender"],
        "frequency": c["frequency_multi"],
        "phys_contact": c["phys_contact"],
        "distance": c["distance"].replace(DISTANCE_FIX),
        "relationship": c["relationship"],
        "setting": c["setting"],
        "location": c["location_multi"],
        "location_fine": c["location_fine_multi"],
        "cnt_home": c["cnt_home"], "cnt_work": c["cnt_work"], "cnt_school": c["cnt_school"],
        "cnt_leisure": c["cnt_leisure"], "cnt_transport": c["cnt_transport"], "cnt_otherplace": c["cnt_otherplace"],
    })
    assert set(cont["part_id"]) <= set(resp["part_id"]), "contacts reference unknown participants"
    return resp[RESPONDENT_COLS], cont[CONTACT_COLS]


def write_tables(out_dir=paths.CLEAN_DIR, raw_dir=paths.RAW_DIR):
    os.makedirs(out_dir, exist_ok=True)
    resp, cont = build_tables(raw_dir)
    resp.to_csv(os.path.join(out_dir, "respondents.csv"), index=False)
    cont.to_csv(os.path.join(out_dir, "contacts.csv"), index=False)
    return resp, cont


def load_respondents(path=paths.RESPONDENTS_CSV):
    return pd.read_csv(path, dtype={"part_id": str, "hh_id": str})


def load_contacts(path=paths.CONTACTS_CSV):
    return pd.read_csv(path, dtype={"part_id": str, "cont_id": str}).sort_values("cont_order", kind="stable")
