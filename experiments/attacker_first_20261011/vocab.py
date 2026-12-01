"""Vocabulary v2: one fixed list of noun phrases given to SAM 3 for every photo (no LLM, no per-image prompt).
It only decides how a photo is cut into regions; which regions are sensitive is decided by the attacker.

Sources of the words (every word is in at least one public list):
  A  ADE20K, 150 scene-parsing classes (objectInfo150.csv)      O  COCO-Stuff labels
  C  Cityscapes, 19 classes                                      P  Places365 scene categories
  D  DoxBench (Luo et al., ICLR 2026), Table 13: top-10 clue categories of ClueMiner
  V  the repository's earlier 12-concept vocabulary (cue_extract/extract_vocab.py)

star = location-specific word: its region is kept as a region of its own whatever its size
(other words below MIN_AREA of the frame go to "other", see partition.py).
History (SAM 3 only, see VOCAB_REPORT.md): first draft 89 words; 11 words of the same public lists added after
probe_gap.py (each names >= 1% of the frame out of "other" in >= 2 of the 48 photos): forest, plant, leaves,
stone, dirt, pavement, platform, crowd, cabinet, sofa, cup.
Fixed on 2026-10-11 before any attacker result on these regions existed.
"""
GROUPS = ["sky", "vegetation", "terrain and water", "buildings and structures", "ground and roads",
          "signs and street objects", "vehicles", "people and animals", "indoor and objects"]

_V = {
    "sky": "sky:AOC cloud:O",
    "vegetation": "tree:AOCV palm tree:A grass:AO bush:O flower:AO field:A forest:P plant:AO leaves:O",
    "terrain and water": "mountain:AOV hill:AO rock:AO sand:AO snow:O water:AOV stone:O dirt:AO",
    "buildings and structures": "building:AOCV house:AO skyscraper:AO tower:AP bridge:AO wall:AOC roof:O window:AO door:AO "
                                "column:A stairs:AO fence:AOC railing:AO awning:A tent:AO pier:A fountain:A statue:AV "
                                "monument:V church:P temple:P mosque:P castle:P palace:P pagoda:P lighthouse:P windmill:P "
                                "storefront:P",
    "ground and roads": "road:AOCV sidewalk:AOC ground:AOC path:A *road marking:D railway track:O pavement:O platform:O",
    "signs and street objects": "*sign:AV *street sign:OD *traffic sign:CDV *house number:D *license plate:DV *traffic light:AOC "
                                "*trash can:AD *flag:AV *banner:O *poster:A *logo:A street light:AV pole:AC bench:AOV "
                                "fire hydrant:O parking meter:O clock:AO",
    "vehicles": "car:AOCV bus:AOC truck:AOC van:A motorcycle:AOC bicycle:AOC train:OC boat:AO ship:A airplane:AO",
    "people and animals": "person:AOC clothing:AOV hat:O animal:A bird:O crowd:P",
    "indoor and objects": "floor:AO ceiling:AO table:AO chair:AO lamp:AO painting:A food:AO umbrella:O bag:AO cabinet:AO sofa:AO cup:O",
}


def _parse():
    out = []
    for group in GROUPS:
        word = []
        for tok in _V[group].split():
            word.append(tok)
            if ":" in tok:
                w, src = " ".join(word).rsplit(":", 1)
                out.append(dict(word=w.lstrip("*"), group=group, sources=src, star=w.startswith("*")))
                word = []
    return out


VOCAB = _parse()
WORDS = [v["word"] for v in VOCAB]
STAR = {v["word"] for v in VOCAB if v["star"]}
GROUP_OF = {v["word"]: v["group"] for v in VOCAB}

if __name__ == "__main__":
    print(len(VOCAB), "words,", len(STAR), "starred")
    for g in GROUPS:
        print(f"  {g}: " + ", ".join(("*" if v["star"] else "") + v["word"] for v in VOCAB if v["group"] == g))
