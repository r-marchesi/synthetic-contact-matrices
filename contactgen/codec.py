"""Versioned diary <-> text codecs.

A codec turns a respondent (row of respondents.csv) into a prompt, a real diary (rows of contacts.csv)
into a completion, and a completion (real or generated) back into contact records with a fixed schema.

  v07  byte-identical to experiments/07_semantic_causal (prompt, [PLAN] line, [CONTACTS] lines)
  v08  v07 + household composition in the prompt (members aged 0-17 and 65+, raw MixIT counts)

Parsed contact schema (all strings, one dict per contact; a zero-contact or unparseable diary yields a
single placeholder row flagged by is_zero_contact / valid_syntax=False):
  location relationship setting age_gap age gender frequency phys distance
  + is_zero_contact valid_syntax declared_total
"""
import math
import re
from collections import Counter

import pandas as pd

LOCATION_ORDER = ["Home", "Work", "School", "Leisure", "Transport", "Other"]
CONTACT_FIELDS = ["location", "relationship", "setting", "age_gap", "age", "gender", "frequency", "phys", "distance"]
DISTANCES = ["Between 1 and 2 meters", "Less than 1 meter", "More than 2 meters"]
PHYSICAL = "Physical contact"
MAX_LINE = 400  # valid contact lines are ~200 chars; longer ones are run-on garbage that makes the
                # lazy CONTACT_LINE regex backtrack catastrophically (one 6k-char line hung exp-07 eval)

INCOME_CODE_TO_LABEL = {
    "1": "Less than 1000€", "2": "1000€-1499€", "3": "1500€-1999€", "4": "2000€-2499€",
    "5": "2500€-2999€", "6": "3000€-3499€", "7": "3500€-3999€", "8": "4000€-4999€",
    "9": "More or equal than 5000€", "Unknown": "Unknown",
}


# ----------------------------------------------------------------------------- value helpers (from exp-07 core.py)
def clean_val(val, is_int=False):
    if val is None or (isinstance(val, float) and math.isnan(val)) or val is pd.NA:
        return "Unknown"
    s = str(val).strip()
    if s.lower() in ["", "nan", "none", "<na>", "unknown", "null"]:
        return "Unknown"
    if is_int:
        try:
            f = float(s)
            if math.isnan(f):
                return "Unknown"
            return str(max(0, int(round(f))))
        except (ValueError, TypeError):
            return "Unknown"
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        s = s[:-2]
    return s.replace("|", "/").replace("\n", " ").strip()


def normalize_location(val):
    s = clean_val(val)
    if s == "Unknown":
        return "Other"
    for loc in LOCATION_ORDER:
        if loc.lower() == s.lower() or loc.lower() in s.lower():
            return loc
    return "Other"


def encode_age_diff(p_age, c_age):
    try:
        d = int(float(c_age)) - int(float(p_age))
    except (ValueError, TypeError):
        return "Unknown"
    return "Younger" if d <= -15 else ("Older" if d >= 15 else "Peer")


def encode_gender(g):
    g = str(g).strip().upper()
    return "Female" if g in ("F", "FEMALE") else ("Male" if g in ("M", "MALE") else "Unknown")


def decode_gender(g):
    s = str(g).strip().upper()
    return "F" if s.startswith("F") else ("M" if s.startswith("M") else "Unknown")


def encode_attendance(raw, occ, required_occ):
    """NA presence_work/presence_school means occupation != Employed/Student (MixIT dictionary)."""
    v = clean_val(raw)
    if v != "Unknown":
        return v
    return "Not applicable" if clean_val(occ) != required_occ else "Unknown"


def encode_frequency(v):
    c = clean_val(v, is_int=True)
    return "Unknown" if c == "Unknown" else f"{c}/14 days"


def decode_frequency(s):
    m = re.match(r"^(\d+)", str(s).strip())
    if m and 1 <= int(m.group(1)) <= 14:
        return m.group(1)
    return "Unknown"


def encode_phys(v):
    s = clean_val(v).lower()
    return "Yes" if s in ("true", "1", "yes") else ("No" if s in ("false", "0", "no") else "Unknown")


def decode_phys(s):
    s = str(s).strip().lower()
    return "True" if (s.startswith("yes") or s == "true") else ("False" if (s.startswith("no") or s == "false") else "Unknown")


def _is_physical(s):
    s = s.lower()
    return s.startswith("physical") or s.startswith("pyshical") or s.startswith("pychical")


def encode_distance(v, phys_yes_no):
    if phys_yes_no == "Yes":
        return PHYSICAL
    d = clean_val(v)
    return PHYSICAL if _is_physical(d) else d


def decode_distance(s, decoded_phys):
    if decoded_phys == "True":
        return PHYSICAL
    s = clean_val(s)
    if _is_physical(s):
        return PHYSICAL
    for d in DISTANCES:
        if d.lower() in s.lower():
            return d
    return "Unknown"


# ----------------------------------------------------------------------------- regexes
PLAN_REGEX = re.compile(
    r"Total:\s*(\d+)\s*\|\s*Cohabitants:\s*(\d+)\s*\|\s*Non-cohabitants:\s*(\d+)\s*\|\s*"
    r"Home:\s*(\d+)\s*\|\s*Work:\s*(\d+)\s*\|\s*School:\s*(\d+)\s*\|\s*"
    r"Leisure:\s*(\d+)\s*\|\s*Transport:\s*(\d+)\s*\|\s*Other:\s*(\d+)", re.IGNORECASE)
CONTACT_LINE_REGEX = re.compile(
    r"-\s*Location:\s*(.*?)\s*\|\s*Relationship:\s*(.*?)\s*\|\s*Setting:\s*(.*?)\s*\|\s*"
    r"Age Difference:\s*(.*?)\s*\|\s*Age:\s*(.*?)\s*\|\s*Gender:\s*(.*?)\s*\|\s*"
    r"Frequency:\s*(.*?)\s*\|\s*Physical Contact:\s*(.*?)\s*\|\s*Distance:\s*(.*?)(?:\r?\n|$)")


def sanitize(text):
    return "\n".join(l for l in str(text or "").split("\n") if len(l) <= MAX_LINE)


# ----------------------------------------------------------------------------- codec
class Codec:
    version = "v07"
    instruction = "Generate the daily epidemiological contact diary for the following participant:\n"

    # ---- respondent side
    def demos(self, r):
        """r: mapping with respondents.csv columns."""
        occ = clean_val(r.get("occupation"))
        work, sch = clean_val(r.get("presence_work")), clean_val(r.get("presence_school"))
        inc = clean_val(r.get("income"), is_int=True)
        return {
            "part_id": str(r["part_id"]).strip(),
            "age": clean_val(r.get("age"), is_int=True),
            "gender": clean_val(r.get("gender")),
            "hh_size": clean_val(r.get("hh_size"), is_int=True),
            "hh_0_17": clean_val(r.get("hh_0_17"), is_int=True),
            "hh_65p": clean_val(r.get("hh_65p"), is_int=True),
            "work_today": work,
            "work_attendance_sem": encode_attendance(work, occ, "Employed"),
            "school_today": sch,
            "school_attendance_sem": encode_attendance(sch, occ, "Student"),
            "occupation": occ,
            "education": clean_val(r.get("education")),
            "income": inc,
            "income_sem": INCOME_CODE_TO_LABEL.get(inc, "Unknown"),
            "region": clean_val(r.get("region")),
        }

    def participant_line(self, d):
        return (f"Age: {d['age']} | Gender: {encode_gender(d['gender'])} | "
                f"Household Size: {d['hh_size']} | Occupation: {d['occupation']} | "
                f"Work Attendance: {d['work_attendance_sem']} | School Attendance: {d['school_attendance_sem']} | "
                f"Education: {d['education']} | Household Income: {d['income_sem']} | Region: {d['region']}")

    def prompt(self, d):
        return self.instruction + "[PARTICIPANT]\n" + self.participant_line(d)

    # ---- diary side
    def completion(self, d, contacts):
        """contacts: DataFrame of this respondent's rows from contacts.csv (raw-file order)."""
        items = []
        for _, row in contacts.iterrows():
            loc = normalize_location(row.get("location"))
            rel = clean_val(row.get("relationship"))
            setting = clean_val(row.get("setting")).lower()
            setting = setting if setting in ("indoor", "outdoor") else "Unknown"
            age = clean_val(row.get("age"), is_int=True)
            phys = encode_phys(row.get("phys_contact"))
            try:
                age_key = int(age)
            except ValueError:
                age_key = 999
            cohab = rel.lower() == "cohabitant"
            items.append({
                "loc": loc, "rel": rel, "setting": setting, "age_diff": encode_age_diff(d["age"], age), "age": age,
                "gender": encode_gender(row.get("gender")), "freq": encode_frequency(row.get("frequency")),
                "phys": phys, "dist": encode_distance(row.get("distance"), phys), "cohab": cohab,
                "_k": (LOCATION_ORDER.index(loc), 0 if cohab else 1, rel, age_key)})
        items.sort(key=lambda x: x["_k"])
        cnt = Counter(c["loc"] for c in items)
        n_cohab = sum(c["cohab"] for c in items)
        plan = (f"[PLAN]\nTotal: {len(items)} | Cohabitants: {n_cohab} | Non-cohabitants: {len(items) - n_cohab} | "
                f"Home: {cnt['Home']} | Work: {cnt['Work']} | School: {cnt['School']} | "
                f"Leisure: {cnt['Leisure']} | Transport: {cnt['Transport']} | Other: {cnt['Other']}")
        if not items:
            return plan + "\n[CONTACTS]\n- None"
        lines = [f"- Location: {c['loc']} | Relationship: {c['rel']} | Setting: {c['setting']} | "
                 f"Age Difference: {c['age_diff']} | Age: {c['age']} | Gender: {c['gender']} | "
                 f"Frequency: {c['freq']} | Physical Contact: {c['phys']} | Distance: {c['dist']}" for c in items]
        return plan + "\n[CONTACTS]\n" + "\n".join(lines)

    def parse(self, part_id, text):
        text = sanitize(text).strip()
        pm = PLAN_REGEX.search(text)
        declared = int(pm.group(1)) if pm else None
        base = {"part_id": str(part_id)}
        if re.search(r"\[CONTACTS\]\s*-\s*None", text, re.IGNORECASE) or declared == 0:
            return [{**base, **{f: "None" for f in CONTACT_FIELDS}, "is_zero_contact": True, "valid_syntax": True,
                     "declared_total": 0 if declared is None else declared}]
        ms = list(CONTACT_LINE_REGEX.finditer(text))
        if not ms:
            return [{**base, **{f: "Unknown" for f in CONTACT_FIELDS}, "is_zero_contact": False, "valid_syntax": False,
                     "declared_total": declared}]
        rows = []
        for m in ms:
            setting = clean_val(m.group(3)).lower()
            diff = clean_val(m.group(4)).lower()
            phys = decode_phys(m.group(8))
            rows.append({**base,
                         "location": normalize_location(m.group(1)),
                         "relationship": clean_val(m.group(2)),
                         "setting": setting if setting in ("indoor", "outdoor") else "Unknown",
                         "age_gap": "Younger_Gen" if "young" in diff else ("Older_Gen" if "old" in diff else ("Peer" if "peer" in diff else "Unknown")),
                         "age": clean_val(m.group(5), is_int=True),
                         "gender": decode_gender(m.group(6)),
                         "frequency": decode_frequency(m.group(7)),
                         "phys": phys,
                         "distance": decode_distance(m.group(9), phys),
                         "is_zero_contact": False, "valid_syntax": True, "declared_total": declared})
        return rows


class CodecV08(Codec):
    version = "v08"

    def participant_line(self, d):
        return (f"Age: {d['age']} | Gender: {encode_gender(d['gender'])} | "
                f"Household Size: {d['hh_size']} | Household members aged 0-17: {d['hh_0_17']} | "
                f"Household members aged 65+: {d['hh_65p']} | Occupation: {d['occupation']} | "
                f"Work Attendance: {d['work_attendance_sem']} | School Attendance: {d['school_attendance_sem']} | "
                f"Education: {d['education']} | Household Income: {d['income_sem']} | Region: {d['region']}")


CODECS = {"v07": Codec, "v08": CodecV08}


def get(version):
    return CODECS[version]()


# ----------------------------------------------------------------------------- dataset helpers
def encode_records(codec, resp, contacts, ids, with_completion=True):
    """-> list of {part_id, demos, prompt[, completion]} in the order of `ids`."""
    r = resp.set_index("part_id", drop=False)
    by_pid = dict(tuple(contacts.groupby("part_id", sort=False))) if with_completion else {}
    empty = contacts.iloc[:0]
    out = []
    for pid in ids:
        d = codec.demos(r.loc[pid])
        rec = {"part_id": pid, "demos": d, "prompt": codec.prompt(d)}
        if with_completion:
            rec["completion"] = codec.completion(d, by_pid.get(pid, empty))
        out.append(rec)
    return out


def parse_frame(codec, part_ids, texts, extra=None):
    """Parse many completions -> DataFrame (one row per contact / placeholder). `extra`: dict of
    equal-length sequences copied onto every row of the corresponding diary (e.g. sample_idx)."""
    rows = []
    extra = extra or {}
    for i, (pid, t) in enumerate(zip(part_ids, texts)):
        ex = {k: v[i] for k, v in extra.items()}
        for row in codec.parse(pid, t):
            row.update(ex)
            rows.append(row)
    df = pd.DataFrame(rows)
    df["part_id"] = df["part_id"].astype(str)
    return df
