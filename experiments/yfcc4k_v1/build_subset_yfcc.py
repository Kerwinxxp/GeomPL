"""Build the YFCC4k 200-image pool (and its first-100 run subset) — `yfcc4k_v1` §3.

Mirrors `scripts/build_subset.py` (recoverable at `git show a814ed7^:scripts/build_subset.py`),
the sampler that produced the im2gps3k line, with one extra filter that im2gps3k did not
need: YFCC4k photos carry *per-image* Creative Commons licences and roughly a third of
them are **NoDerivs**.  A masked / inpainted view of a photo is a derivative work, so ND
rows are excluded from the sampling frame.

Protocol (deliberately identical to im2gps3k except for the licence filter):

  1. read `data/yfcc4k/yfcc4k_places365.csv`; `random.seed(42)`; `random.shuffle(rows)`;
  2. walk the shuffled order and keep a row when **all** of
       (a) its JPEG exists in the unzipped image dir,
       (b) `min(w, h) >= 200` px after decode,
       (c) its licence allows derivatives (CC-BY / BY-SA / BY-NC / BY-NC-SA / CC0 / PDM;
           anything whose licence name or URL says "NoDerivs"/"nd" is dropped),
       (d) Nominatim reverse at `zoom=3` yields a non-null country (1.1 s throttle,
           disk-cached).
     No face filter, no content filter, no manual look at the images before freezing —
     the same discipline as the im2gps3k sample.
  3. stop at 200 kept rows — the pool.  The first 100 (still in the seeded order) are the
     run; all 200 build the gallery, so every scored image's `gt_label` exists.
  4. render a working copy per kept row into `data/yfcc4k/images1024/<image_id>`: the
     Flickr `_b` (1024) / `_c` (800) size when it is still live — the same hi-res
     re-fetch `scripts/fetch_hires50.py` did for im2gps3k — otherwise the shipped zip
     image, LANCZOS-downscaled (never upscaled) to a 1024 px long side.  `image_source`
     records which of the two was used, per image.

Usage:  python experiments/yfcc4k_v1/build_subset_yfcc.py [--n 200] [--no-hires]
"""
import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DATA = os.path.join(ROOT, "data", "yfcc4k")
CSV_PATH = os.path.join(DATA, "yfcc4k_places365.csv")
IMG_OUT = os.path.join(DATA, "images1024")
GEO_CACHE = os.path.join(DATA, "geocode_cache_yfcc.json")
UA = {"User-Agent": "GeoBayes-reproduction/0.1 (academic; xinpengxie2000@gmail.com)"}

MAX_SIDE = 1024
MIN_SIDE = 200

_last_nominatim = [0.0]


# ---------------------------------------------------------------- csv columns

def col_index(header, row):
    """Locate the columns that carry no usable header name, *by content*.

    `yfcc4k_places365.csv` names only `IMG_ID`, `LON` and `LAT`; the licence pair and the
    farm/server/secret triple sit in numerically-named columns whose position must not be
    assumed.  Returns a dict of column indices.
    """
    idx = {"img_id": header.index("IMG_ID"), "lon": header.index("LON"),
           "lat": header.index("LAT")}
    lic_url = next(i for i, v in enumerate(row)
                   if "creativecommons.org" in (v or "").lower())
    idx["licence_url"] = lic_url
    idx["licence"] = lic_url - 1          # the name always precedes its URL
    page = next(i for i, v in enumerate(row) if "flickr.com/photos/" in (v or "").lower())
    idx["flickr_url"] = page
    direct = next(i for i, v in enumerate(row) if "staticflickr.com/" in (v or "").lower())
    idx["direct_url"] = direct
    return idx


def server_secret(direct_url):
    """`http://farmN.staticflickr.com/<server>/<photoid>_<secret>.jpg` -> (server, secret).

    Parsed out of the URL rather than read from the numerically-named farm/server/secret
    columns, so a shifted column layout cannot silently produce a wrong hi-res URL.
    Returns (None, None) when the URL does not have that shape.
    """
    try:
        tail = (direct_url or "").rsplit("/", 2)
        server, fname = tail[-2], tail[-1]
        secret = fname.rsplit("_", 1)[-1].split(".")[0]
        if server.isdigit() and secret:
            return server, secret
    except Exception:
        pass
    return None, None


def allows_derivatives(name, url):
    """False for any NoDerivs licence, True for every other CC variant present here.

    Both fields are checked: the name says `...-NoDerivs License`, the URL says
    `/licenses/by-nd/` or `/licenses/by-nc-nd/`.  Public-domain marks (CC0 / PDM) and the
    four derivative-permitting CC licences pass.
    """
    n = (name or "").lower().replace(" ", "")
    u = (url or "").lower()
    if "noderiv" in n or "-nd/" in u or "/nd/" in u or u.rstrip("/").endswith("/nd"):
        return False
    return True


# ---------------------------------------------------------------- geocoding

def reverse_country(lat, lon, cache):
    key = f"{lat:.5f},{lon:.5f}"
    if key in cache:
        return cache[key]
    wait = 1.1 - (time.time() - _last_nominatim[0])
    if wait > 0:
        time.sleep(wait)
    url = (f"https://nominatim.openstreetmap.org/reverse?lat={lat}&lon={lon}"
           f"&format=jsonv2&zoom=3&accept-language=en")
    req = urllib.request.Request(url, headers=UA)
    _last_nominatim[0] = time.time()
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=20).read())
        result = {"country": d.get("address", {}).get("country"),
                  "code": d.get("address", {}).get("country_code")}
    except Exception as e:
        result = {"country": None, "code": None, "error": str(e)}
    cache[key] = result
    return result


# ---------------------------------------------------------------- images

def fetch_hires(photo_id, server, secret):  # noqa: D401
    """Flickr `_b` (1024) -> `_c` (800); returns raw JPEG bytes or None.

    Identical fallback ladder to `scripts/fetch_hires50.py`; the bare (500 px) size is
    *not* tried, because that is what the shipped zip already holds.
    """
    from PIL import Image
    if not server or not secret:
        return None
    base = f"https://live.staticflickr.com/{server}/{photo_id}_{secret}"
    for tag in ("_b", "_c"):
        try:
            req = urllib.request.Request(f"{base}{tag}.jpg", headers=UA)
            data = urllib.request.urlopen(req, timeout=25).read()
            im = Image.open(io.BytesIO(data))
            if min(im.size) < MIN_SIDE:      # Flickr placeholder / deleted-photo image
                continue
            return data, im.size, tag
        except Exception:
            continue
    return None


def render_working_copy(src_path, dst_path):
    """LANCZOS **downscale only** to a 1024 px long side, quality 95. -> (w, h)."""
    from PIL import Image
    im = Image.open(src_path).convert("RGB")
    if max(im.size) > MAX_SIDE:
        s = MAX_SIDE / max(im.size)
        im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))),
                       Image.LANCZOS)
    im.save(dst_path, "JPEG", quality=95)
    return im.size


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="pool size")
    ap.add_argument("--run-n", type=int, default=0,
                    help="also write a plain first-N slice of the pool (0 = don't). The "
                         "run manifests are normally cut by fill_gt_labels.py --emit "
                         "instead, which additionally requires gt_label to be in the "
                         "gallery so the sweep skips nothing")
    ap.add_argument("--image-dir", default=None,
                    help="unzipped yfcc4k image dir (default: auto-detect under data/yfcc4k)")
    ap.add_argument("--no-hires", action="store_true",
                    help="skip the Flickr re-fetch; use the shipped zip image for every row")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    img_dir = args.image_dir or detect_image_dir()
    os.makedirs(IMG_OUT, exist_ok=True)

    with open(CSV_PATH, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header, rows = rows[0], rows[1:]
    idx = col_index(header, rows[0])
    print(f"csv: {len(rows)} rows; columns {idx}", flush=True)

    random.seed(args.seed)
    random.shuffle(rows)

    cache = json.load(open(GEO_CACHE, encoding="utf-8")) if os.path.exists(GEO_CACHE) else {}
    rej = {"not_local": 0, "too_small": 0, "no_derivatives": 0, "no_country": 0,
           "bad_row": 0}
    src_counts = {}
    kept = []
    t0 = time.time()
    try:
        for row in rows:
            if len(kept) >= args.n:
                break
            try:
                raw_id = row[idx["img_id"]]
                lat, lon = float(row[idx["lat"]]), float(row[idx["lon"]])
            except Exception:
                rej["bad_row"] += 1
                continue
            licence = row[idx["licence"]]
            licence_url = row[idx["licence_url"]]

            local = os.path.join(img_dir, raw_id)
            reasons = []
            wh = None
            if not os.path.exists(local):
                reasons.append("not_local")
            else:
                try:
                    from PIL import Image
                    wh = Image.open(local).size
                    if min(wh) < MIN_SIDE:
                        reasons.append("too_small")
                except Exception:
                    reasons.append("not_local")
            if not allows_derivatives(licence, licence_url):
                reasons.append("no_derivatives")
            if reasons:
                for r in reasons:
                    rej[r] += 1
                continue

            geo = reverse_country(lat, lon, cache)
            if not geo.get("country"):
                rej["no_country"] += 1
                continue

            photo_id = raw_id[:-4] if raw_id.lower().endswith(".jpg") else raw_id
            image_id = f"yfcc_{photo_id}.jpg"
            dst = os.path.join(IMG_OUT, image_id)
            source, size_tag = "zip", None
            if os.path.exists(dst):
                from PIL import Image
                out_wh = Image.open(dst).size
                source = "cached"
            else:
                server, secret = server_secret(row[idx["direct_url"]])
                got = None if args.no_hires else fetch_hires(photo_id, server, secret)
                if got:
                    data, out_wh, size_tag = got
                    with open(dst, "wb") as fh:
                        fh.write(data)
                    source = f"flickr{size_tag}"
                else:
                    out_wh = render_working_copy(local, dst)
                    source = "zip"
            src_counts[source] = src_counts.get(source, 0) + 1

            kept.append({
                "image_id": image_id,
                "path": f"data/yfcc4k/images1024/{image_id}",
                "lat": lat, "lon": lon,
                "gt_country": geo["country"], "gt_code": geo["code"],
                "licence": licence, "licence_url": licence_url,
                "photo_id": photo_id,
                "image_source": source,
                "zip_size": list(wh), "size": list(out_wh),
                "sha256": sha256_file(dst),
            })
            print(f"[{len(kept)}/{args.n}] {image_id:26s} {out_wh[0]}x{out_wh[1]} "
                  f"({source}) -> {geo['country']}  ({time.time()-t0:.0f}s)", flush=True)
    finally:
        json.dump(cache, open(GEO_CACHE, "w", encoding="utf-8"))

    write_jsonl(os.path.join(DATA, f"subset_yfcc{args.n}.jsonl"), kept)
    if args.run_n:
        write_jsonl(os.path.join(DATA, f"subset_yfcc{args.run_n}.jsonl"), kept[:args.run_n])

    meta = {
        "n_pool": len(kept), "n_run": min(args.run_n, len(kept)), "seed": args.seed,
        "csv_rows": len(rows), "image_dir": os.path.relpath(img_dir, ROOT).replace("\\", "/"),
        "rejected": rej,
        "filters": ["(a) jpeg present in the unzipped image dir",
                    f"(b) min(w, h) >= {MIN_SIDE} px",
                    "(c) licence permits derivatives (no NoDerivs)",
                    "(d) Nominatim reverse zoom=3 returns a country"],
        "filter_order": "a/b/c evaluated together (all counted), d only for rows passing a-c",
        "image_source_counts": src_counts,
        "licence_counts": tally(kept, "licence"),
        "note": ("availability bias: sampled from the shipped zip, not from live Flickr; "
                 "working copies prefer the live Flickr _b (1024) / _c (800) size and "
                 "fall back to the zip image downscaled to a 1024 px long side"),
    }
    json.dump(meta, open(os.path.join(DATA, "subset_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\nmeta:", json.dumps(meta, ensure_ascii=False, indent=1), flush=True)


def tally(rows, key):
    c = {}
    for r in rows:
        c[r[key]] = c.get(r[key], 0) + 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} -> {os.path.relpath(path, ROOT)}", flush=True)


def detect_image_dir():
    """The unzipped yfcc4k image folder: the deepest dir under data/yfcc4k holding *.jpg."""
    best, best_n = None, 0
    for dirpath, dirnames, filenames in os.walk(DATA):
        if os.path.basename(dirpath) in ("images1024", ".cache"):
            dirnames[:] = []
            continue
        n = sum(1 for f in filenames if f.lower().endswith(".jpg"))
        if n > best_n:
            best, best_n = dirpath, n
    if not best:
        raise SystemExit(f"no unzipped jpegs found under {DATA}")
    print(f"image dir: {best} ({best_n} jpegs)", flush=True)
    return best


if __name__ == "__main__":
    main()
