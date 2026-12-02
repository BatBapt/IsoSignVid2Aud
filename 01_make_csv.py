import argparse, json
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--json", required=True)
p.add_argument("--video_dir", required=True)
p.add_argument("--out_dir", required=True)
a = p.parse_args()

rows = []
for e in json.load(open(a.json, encoding="utf-8")):
    for i in e["instances"]:
        rows.append({
            "Video file": f'{i["video_id"]}.mp4',
            "Gloss": e["word_label"],
            "Text": e["clean_text"],
            "Participant ID": i["signer_id"],
            "hand": i["hand"],
            "split": i["split"],
            "duration": i["duration"],
            "fps": i["fps"],
        })
df = pd.DataFrame(rows)

missing = [f for f in df["Video file"] if not (Path(a.video_dir) / f).exists()]
print("clips:", len(df), "| words:", df.Gloss.nunique(), "| missing files:", len(missing))

out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
for s in ["train", "val", "test"]:
    df[df.split == s].to_csv(out / f"{s}.csv", index=False)

tr, va, te = (df[df.split == s] for s in ["train", "val", "test"])
n = tr.groupby("Gloss").size()
print("train clips:", len(tr), "| val clips:", len(va), "| test clips:", len(te))
print("words with no train clip:", df.Gloss.nunique() - n.size)
print("train clips per word:\n", n.value_counts().sort_index().to_string())
print("signers train/test:", tr["Participant ID"].nunique(), te["Participant ID"].nunique(),
      "| overlap:", len(set(tr["Participant ID"]) & set(te["Participant ID"])))
print("val words:", va.Gloss.nunique(),
      "| val words without train clip:", len(set(va.Gloss) - set(tr.Gloss)))
print("val signers in train:", len(set(va["Participant ID"]) & set(tr["Participant ID"])))
print("duration (s):\n", df.duration.describe().round(2).to_string())
print("fps:", df.fps.unique())