import json
from pathlib import Path
from datasets import load_dataset

OUTPUT_PATH = Path("data/raw/problems.jsonl")
TARGET_COUNT = 500


def normalize_id(raw_id: str, contest_id: str) -> tuple[str, str]:
    """Convert dataset id like '1900_C' or '1900/C' into ('1900C', 'C')."""
    clean = raw_id.replace("/", "_").strip()
    if "_" in clean:
        cid, idx = clean.split("_", 1)
        return f"{cid}{idx}", idx
    idx = clean.removeprefix(str(contest_id))
    return clean, idx


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("open-r1/codeforces", split="train", streaming=True)

    saved = 0
    with OUTPUT_PATH.open("w", encoding="utf-8") as out:
        for row in ds:
            raw_rating = row.get("rating")
            try:
                rating = int(raw_rating)
            except (TypeError, ValueError):
                continue

            description = (row.get("description") or "").strip()
            editorial = (row.get("editorial") or "").strip()
            tags = row.get("tags") or []

            if not description or not editorial:
                continue
            if not (800 <= rating <= 2000) or "*special" in tags:
                continue

            contest_id = str(row.get("contest_id") or "")
            problem_id, index = normalize_id(str(row.get("id") or ""), contest_id)

            record = {
                "problem_id": problem_id,
                "contest_id": contest_id,
                "index": index,
                "name": row.get("title") or problem_id,
                "rating": rating,
                "tags": tags,
                "url": f"https://codeforces.com/problemset/problem/{contest_id}/{index}",
                "editorial_url": f"https://codeforces.com/contest/{contest_id}",
                "statement": description,
                "editorial": editorial,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            saved += 1
            if saved % 50 == 0:
                print(f"Saved {saved}/{TARGET_COUNT} problems...")
            if saved >= TARGET_COUNT:
                break

    print(f"Done! Saved {saved} problems to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()