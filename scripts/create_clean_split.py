"""Split the original photos into datasets/clean/{train,val,test}.

Run from the project root: uv run python scripts/create_clean_split.py

The aug_* files are skipped because they are altered copies of other photos.
Augmentation belongs in the training transforms, after the split.
"""
import csv
import random
import shutil
from pathlib import Path

FULL_DIR = Path("datasets/full")
CLEAN_DIR = Path("datasets/clean")
SEED = 42
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Photos of the same date taken twice (checked by eye).
# Each pair must stay in the same split.
SAME_DATE = {
    "Ajwa": [("Ajwa Date (57).JPG", "Ajwa Date (60).JPG")],
    "Aseel": [
        ("Aseel (14).jpg", "Aseel (17).jpg"),
        ("Aseel (22).jpg", "Aseel (23).jpg"),
        ("Aseel (45).jpg", "Aseel (51).jpg"),
        ("Aseel (53).jpg", "Aseel (57).jpg"),
        ("Aseel (81).jpg", "Aseel (82).jpg"),
        ("Aseel (98).jpg", "Aseel (101).jpg"),
        ("Aseel (109).jpg", "Aseel (112).jpg"),
        ("Aseel (128).jpg", "Aseel (129).jpg"),
    ],
    "Fasli-Toto": [
        ("Fasil_Toto (10).jpg", "Fasil_Toto (13).jpg"),
        ("Fasil_Toto (55).jpg", "Fasil_Toto (56).jpg"),
        ("Fasil_Toto (76).jpg", "Fasil_Toto (81).jpg"),
    ],
    "Galaxy": [
        ("Galaxy Date (85).JPG", "Galaxy Date (86).JPG"),
        ("Galaxy Date (89).JPG", "Galaxy Date (90).JPG"),
        ("Galaxy Date (188).JPG", "Galaxy Date (189).JPG"),
    ],
    "Medjool": [("Medjool Date (36).JPG", "Medjool Date (37).JPG")],
    "Shaishe": [("Shaishe Date (5).JPG", "Shaishe Date (6).JPG")],
}


def make_groups(class_name, names):
    """Return lists of filenames that must stay together (mostly one per list)."""
    pairs = [list(pair) for pair in SAME_DATE.get(class_name, [])]
    paired = {name for pair in pairs for name in pair}
    missing = paired - set(names)
    if missing:
        raise SystemExit(f"Listed in SAME_DATE but not found: {sorted(missing)}")
    return pairs + [[name] for name in names if name not in paired]


def split_class(class_name, names, rng):
    """Shuffle the groups, fill test, then val, and put the rest in train."""
    groups = make_groups(class_name, names)
    rng.shuffle(groups)

    test_size = round(len(names) * TEST_RATIO)
    val_size = round(len(names) * VAL_RATIO)
    splits = {"train": [], "val": [], "test": []}

    for group in groups:
        if len(splits["test"]) < test_size:
            splits["test"] += group
        elif len(splits["val"]) < val_size:
            splits["val"] += group
        else:
            splits["train"] += group
    return splits


def main():
    if CLEAN_DIR.exists():
        raise SystemExit(f"{CLEAN_DIR} already exists. Delete it first to rebuild the split.")

    rng = random.Random(SEED)
    rows = []
    print(f"{'Class':12s} {'Train':>6s} {'Val':>5s} {'Test':>5s}")

    for class_dir in sorted(p for p in FULL_DIR.iterdir() if p.is_dir()):
        names = sorted(p.name for p in class_dir.iterdir() if not p.name.startswith("aug_"))
        splits = split_class(class_dir.name, names, rng)

        for split, split_names in splits.items():
            target = CLEAN_DIR / split / class_dir.name
            target.mkdir(parents=True)
            for name in sorted(split_names):
                shutil.copy2(class_dir / name, target / name)
                rows.append([split, class_dir.name, name])

        print(f"{class_dir.name:12s} {len(splits['train']):6d} {len(splits['val']):5d} {len(splits['test']):5d}")

    with open(CLEAN_DIR / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "class_name", "filename"])
        writer.writerows(rows)

    print(f"Total photos: {len(rows)}")


if __name__ == "__main__":
    main()
