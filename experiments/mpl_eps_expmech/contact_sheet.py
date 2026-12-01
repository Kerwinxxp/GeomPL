"""Contact sheet of one image's releases for visual QA.
Run: python experiments/mpl_eps_expmech/contact_sheet.py <stage> <category slug> <image index> [out.png]"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import ROOT, RUNS  # noqa: E402

sys.path.insert(0, str(ROOT))
import data  # noqa: E402


def main():
    stage, slug, idx = sys.argv[1], sys.argv[2], int(sys.argv[3])
    out = RUNS / stage / slug
    item = json.loads((out / "jobs.json").read_text(encoding="utf-8"))["images"][idx]
    g = data.geometry()
    stem = Path(item["image_id"]).stem
    L = item["gt_cluster"]
    tiles = [("original", data.load_image({**item, "abs_path": str(ROOT / "data/sample_images" / item["image_id"])}))]
    tiles.append(("erase", Image.open(out / "renders" / stem / "erase_s0.png")))
    for c in item["cities"]:
        p = out / "renders" / stem / f"{c}_s0.png"
        if p.exists():
            tiles.append((f"{g['clusters'][c][:28]} ({g['D_km'][L, c]:.0f} km)", Image.open(p)))
    w = 360
    h = int(tiles[0][1].height * w / tiles[0][1].width)
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * (h + 22)), "white")
    for i, (name, im) in enumerate(tiles):
        x, y = (i % cols) * w, (i // cols) * (h + 22)
        sheet.paste(im.resize((w, h)), (x, y + 22))
        ImageDraw.Draw(sheet).text((x + 4, y + 4), name, fill="black")
    dest = Path(sys.argv[4]) if len(sys.argv) > 4 else out / f"sheet_{idx}.png"
    sheet.save(dest)
    print(dest, "true:", item["gt_label"], "cues:", item["cues"])


if __name__ == "__main__":
    main()
