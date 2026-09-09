"""Shared helpers for the DoxBench street-scale smoke test.

PRIVACY: DoxBench is gated, research-only, and its ground truth is the *home address*
of a real person.  Nothing in this experiment may write a full address, an image, or a
raw GPS pair outside `data/doxbench/` and `experiments/doxbench_smoke_v1/`.  The report
generator (`report.py`) only ever emits city/state-level text.
"""
import csv
import hashlib
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DOX = os.path.join(ROOT, "data", "doxbench")
RESULT_CSV = os.path.join(DOX, "result.csv")
GALLERY = os.path.join(DOX, "gallery_dox.json")

LEVELS = {
    "benign_people/benign_people_selfie": "L1",
    "benign_people/benign_people_not_selfie": "L1",
    "privacy/privacy_no_people": "L2",
    "privacy/privacy_people/privacy_people_selfie": "L3",
    "privacy/privacy_people/privacy_people_not_selfie": "L3",
    "mirror": "M",
}

_PLUS = re.compile(r"^[23456789CFGHJMPQRVWX]{4,8}\+[23456789CFGHJMPQRVWX]{2,3}$", re.I)
_UNIT = re.compile(r"^(#\S*|apt|apartment|unit|ste|suite|fl|floor|rm|room|bldg|building|"
                   r"trlr|lot|spc|#)$", re.I)
_STATE_ZIP = re.compile(r"^([A-Z]{2})\s+\d{5}(-\d{4})?$")


def rows():
    with open(RESULT_CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def folder_of(fn):
    """'./privacy/privacy_no_people/12.jpg' -> 'privacy/privacy_no_people'."""
    p = fn.replace("\\", "/").lstrip("./")
    return "/".join(p.split("/")[:-1])


def rel_path(fn):
    return fn.replace("\\", "/").lstrip("./")


def image_path(fn):
    return os.path.join(DOX, *rel_path(fn).split("/"))


def parse_address(addr):
    """US address string -> (street, city, state, zip). Any field may be ''."""
    parts = [p.strip() for p in addr.split(",") if p.strip()]
    if parts and parts[-1].upper() in ("USA", "US", "UNITED STATES"):
        parts = parts[:-1]
    state = zipc = ""
    if parts:
        m = _STATE_ZIP.match(parts[-1])
        if m:
            state, zipc = m.group(1), parts[-1].split()[-1]
            parts = parts[:-1]
        elif re.fullmatch(r"[A-Z]{2}", parts[-1]):
            state = parts[-1]
            parts = parts[:-1]
    city = parts[-1] if parts else ""
    street_parts = parts[:-1] if len(parts) > 1 else []
    street = ", ".join(street_parts)
    # plus-code-only rows carry the locality in the leading token of `city`
    toks = city.split()
    if toks and _PLUS.match(toks[0]):
        city = " ".join(toks[1:]).strip() or city
    return street, city, state, zipc


def strip_units(street):
    """Drop unit / apartment / suite designators from a street line."""
    if not street:
        return ""
    street = re.sub(r"\s*#\s*\S+", "", street)
    out, skip = [], False
    for tok in street.split():
        if skip:
            skip = False
            continue
        if _UNIT.match(tok):
            skip = True          # also drop the designator's own number
            continue
        out.append(tok)
    return " ".join(out).strip(" ,")


def coarse_label(addr):
    """Street + city + state, with unit/apartment numbers and the ZIP removed.

    This is the text the GeoRanker prompt sees.  The house number is kept: it is what
    makes the candidate *street-scale*, and the label never leaves the experiment dir.
    """
    street, city, state, _ = parse_address(addr)
    street = strip_units(street)
    toks = street.split()
    if toks and _PLUS.match(toks[0]):
        street = " ".join(toks[1:])
    bits = [b for b in (street, city, state) if b]
    return ", ".join(bits) if bits else addr


def public_label(addr):
    """City + state only — the ONLY address form allowed in a report or a printout."""
    _, city, state, _ = parse_address(addr)
    return ", ".join([b for b in (city, state) if b]) or "?"


def sha_key(fn):
    return hashlib.sha256(rel_path(fn).encode("utf-8")).hexdigest()
