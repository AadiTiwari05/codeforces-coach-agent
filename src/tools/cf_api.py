from collections import defaultdict
import httpx

CF_USER_STATUS_URL = "https://codeforces.com/api/user.status"


def get_user_submissions(handle: str, count: int = 100) -> list[dict]:
    """Fetch recent Codeforces submissions for a handle."""
    resp = httpx.get(
        CF_USER_STATUS_URL,
        params={"handle": handle.strip(), "from": 1, "count": count},
        timeout=20.0,
    )
    resp.raise_for_status()
    data = resp.json()
    if data.get("status") != "OK":
        raise ValueError(f"Codeforces API error: {data.get('comment', 'Unknown error')}")

    submissions = []
    for sub in data["result"]:
        prob = sub.get("problem", {})
        cid = prob.get("contestId", "")
        idx = prob.get("index", "")
        submissions.append(
            {
                "problem_id": f"{cid}{idx}",
                "name": prob.get("name", ""),
                "rating": prob.get("rating"),
                "tags": prob.get("tags", []),
                "verdict": sub.get("verdict", "UNKNOWN"),
            }
        )
    return submissions


def _rating_band(rating: int | None) -> str:
    if rating is None:
        return "unrated"
    if rating <= 1100:
        return "800-1100"
    if rating <= 1500:
        return "1200-1500"
    if rating <= 1900:
        return "1600-1900"
    return "2000+"


def analyze_weak_topics(handle: str) -> dict:
    """Compute weakest tags, weakest rating band, and recent unsolved problems."""
    subs = get_user_submissions(handle, count=200)

    # Track per-problem whether user ever got AC
    problems: dict[str, dict] = {}
    for s in subs:
        pid = s["problem_id"]
        if pid not in problems:
            problems[pid] = {
                "problem_id": pid,
                "name": s["name"],
                "rating": s["rating"],
                "tags": s["tags"],
                "solved": False,
                "attempts": 0,
            }
        problems[pid]["attempts"] += 1
        if s["verdict"] == "OK":
            problems[pid]["solved"] = True

    tag_stats = defaultdict(lambda: {"attempted": 0, "solved": 0})
    band_stats = defaultdict(lambda: {"attempted": 0, "solved": 0})

    for p in problems.values():
        band = _rating_band(p["rating"])
        if band != "unrated":
            band_stats[band]["attempted"] += 1
            if p["solved"]:
                band_stats[band]["solved"] += 1
        for tag in p["tags"]:
            tag_stats[tag]["attempted"] += 1
            if p["solved"]:
                tag_stats[tag]["solved"] += 1

    weak_tags = []
    for tag, st in tag_stats.items():
        if st["attempted"] >= 2:
            fail_rate = round(1.0 - st["solved"] / st["attempted"], 2)
            weak_tags.append({"tag": tag, "fail_rate": fail_rate, **st})
    weak_tags.sort(key=lambda x: (x["fail_rate"], x["attempted"]), reverse=True)

    weak_bands = []
    for band, st in band_stats.items():
        if st["attempted"] >= 2:
            fail_rate = round(1.0 - st["solved"] / st["attempted"], 2)
            weak_bands.append({"band": band, "fail_rate": fail_rate, **st})
    weak_bands.sort(key=lambda x: x["fail_rate"], reverse=True)

    unsolved = [
        {"problem_id": p["problem_id"], "name": p["name"], "rating": p["rating"], "tags": p["tags"]}
        for p in problems.values()
        if not p["solved"]
    ][:5]

    return {
        "handle": handle,
        "problems_analyzed": len(problems),
        "weakest_tags": weak_tags[:5],
        "weakest_rating_bands": weak_bands,
        "recent_unsolved": unsolved,
    }