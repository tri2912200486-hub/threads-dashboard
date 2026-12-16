"""
build_dashboard.py — Turn the CSVs in ./data into a self-contained dashboard at ./docs/index.html
(GitHub Pages serves the /docs folder).

Usage:
  python build_dashboard.py                    # real data in ./data
  python build_dashboard.py --data data_demo   # simulated data; the page then shows a "DEMO DATA" banner
"""
import argparse
import json
import os
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
LOCAL_TZ = "Asia/Ho_Chi_Minh"  # the audience's time zone; posting-time analysis uses it
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SLOTS = ["00-06", "06-09", "09-12", "12-15", "15-18", "18-21", "21-24"]
SLOT_EDGES = [0, 6, 9, 12, 15, 18, 21, 24]
MIN_POSTS = 3   # groups with fewer posts are hidden (too noisy to compare)
LOW_N = 8       # groups below this are flagged as low-confidence and excluded from findings
HEAT_MIN = 2    # heatmap cells need at least this many posts
MAIN_THEMES = ["Western Food", "Asian Food", "Café & Brunch", "Matcha & Tea", "Dessert & Bakery"]
CAPTION_TYPES = ["Emotional hook", "Question", "Personal story", "Promotional", "Informational"]


def read(folder, name, **kw):
    p = os.path.join(folder, name)
    return pd.read_csv(p, encoding="utf-8-sig", **kw) if os.path.exists(p) else None


def load(folder):
    posts = read(folder, "posts.csv", dtype={"id": str})
    if posts is None or posts.empty:
        raise SystemExit(f"No posts.csv in {folder}. Run threads_fetch.py first.")
    for m in ["views", "likes", "replies", "reposts", "quotes", "shares"]:
        posts[m] = pd.to_numeric(posts.get(m, 0), errors="coerce").fillna(0)
    posts["ts"] = pd.to_datetime(posts["timestamp"], utc=True).dt.tz_convert(LOCAL_TZ)
    posts["engagement"] = posts[["likes", "replies", "reposts", "quotes", "shares"]].sum(axis=1)
    v = posts["views"].where(posts["views"] > 0)
    posts["er"] = posts["engagement"] / v
    for m in ["replies", "shares", "reposts"]:
        posts[f"{m}_per_1k"] = 1000 * posts[m] / v
    posts["weekday"] = posts["ts"].dt.dayofweek
    posts["slot"] = pd.cut(posts["ts"].dt.hour, SLOT_EDGES, right=False, labels=SLOTS)
    text = posts["text"].fillna("")
    posts["text_len"] = text.str.len().clip(lower=1)
    posts["has_question"] = text.str.contains(r"\?")
    posts["has_emoji"] = text.str.contains(r"[\U0001F300-\U0001FAFF❤]")

    # Manual labels: content theme ("category") and writing style ("caption_type")
    tags = read(folder, "tags.csv", dtype=str, sep=None, engine="python", keep_default_na=False)  # "," or ";"
    posts["category"], posts["caption_type"] = None, None
    if tags is not None:
        tags.columns = [c.strip().strip('"') for c in tags.columns]
        for col in ["category", "caption_type"]:
            if col in tags and tags[col].str.strip().ne("").any():
                lab = tags.set_index("id")[col].str.strip()
                posts[col] = posts["id"].map(lab).fillna("").replace("", "Untagged")

    p90 = posts["views"].quantile(0.9)  # "viral" = top 10% of this account's posts
    posts["viral"] = posts["views"] >= p90
    return posts, p90, read(folder, "daily_views.csv"), read(folder, "followers_history.csv"), read(folder, "demographics.csv")


def group_stats(posts, col, order=None):
    g = posts.groupby(col, observed=True).agg(
        posts_n=("id", "count"), median_views=("views", "median"),
        q1=("views", lambda s: s.quantile(0.25)), q3=("views", lambda s: s.quantile(0.75)),
        median_er=("er", "median"), viral_rate=("viral", "mean"),
        replies_1k=("replies_per_1k", "median"), shares_1k=("shares_per_1k", "median"),
        reposts_1k=("reposts_per_1k", "median")).reset_index()
    g = g[(g["posts_n"] >= MIN_POSTS) & (g[col].astype(str) != "Untagged")].copy()
    g["low_n"] = g["posts_n"] < LOW_N
    if order:
        g[col] = pd.Categorical(g[col], order, ordered=True)
        g = g.sort_values(col)
    else:
        g = g.sort_values("median_views", ascending=False)
    g[col] = g[col].astype(str)
    return g


def clean(o):
    """Make numpy / NaN values JSON-safe."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else float(o)
    return o


def pct_change(a, b):
    return None if not b else (a - b) / b


def model_frame(posts):
    d = posts.copy()
    d["theme"] = d["category"].where(d["category"].isin(MAIN_THEMES), "Other")
    # Questions (n is small) are pooled with emotional hooks as "conversational hooks"
    d["ctype"] = d["caption_type"].replace({"Question": "Emotional hook"})
    d["emoji"] = d["has_emoji"].astype(int)
    d["log_len"] = np.log(d["text_len"])
    d["prime"] = d["ts"].dt.hour.between(18, 20).astype(int)
    d["months"] = (d["ts"] - d["ts"].min()).dt.total_seconds() / 86400 / 30.4
    d["log_views"] = np.log(d["views"].clip(lower=1))
    return d


def regression(posts):
    """Same model as analysis/threads_regression.Rmd: OLS on log(views) with HC3 robust SEs.
    Returns unadjusted vs adjusted associations as % differences in views, with 95% CIs."""
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return None
    if posts["category"].isna().all() or posts["caption_type"].isna().all() or len(posts) < 40:
        return None
    labelled = posts[(posts["category"] != "Untagged") & (posts["caption_type"] != "Untagged")]
    d = model_frame(labelled)
    if "Matcha & Tea" not in set(d["theme"]) or "Informational" not in set(d["ctype"]):
        return None
    TH, CT = 'C(theme, Treatment("Matcha & Tea"))', 'C(ctype, Treatment("Informational"))'
    full = smf.ols(f"log_views ~ {TH} + {CT} + log_len + emoji + prime + months", d).fit(cov_type="HC3")
    spec = [  # (label, term in full model, formula for the unadjusted model, scale)
        ("Conversational hook vs informational caption", f"{CT}[T.Emotional hook]", f"log_views ~ {CT}", 1),
        ("Promotional vs informational caption", f"{CT}[T.Promotional]", f"log_views ~ {CT}", 1),
        ("Personal story vs informational caption", f"{CT}[T.Personal story]", f"log_views ~ {CT}", 1),
        ("Western Food vs Matcha & Tea", f"{TH}[T.Western Food]", f"log_views ~ {TH}", 1),
        ("Asian Food vs Matcha & Tea", f"{TH}[T.Asian Food]", f"log_views ~ {TH}", 1),
        ("Emoji in caption", "emoji", "log_views ~ emoji", 1),
        ("Caption twice as long", "log_len", "log_views ~ log_len", np.log(2)),
        ("Posted 18–21h", "prime", "log_views ~ prime", 1),
        ("Each month of page age", "months", "log_views ~ months", 1),
    ]
    rows = []
    for label, term, raw_f, k in spec:
        if term not in full.params:
            continue
        raw = smf.ols(raw_f, d).fit(cov_type="HC3")
        rb = raw.params.get(term, np.nan)
        b, se, p = full.params[term], full.bse[term], full.pvalues[term]
        to_pct = lambda x: 100 * (np.exp(x * k) - 1)
        rows.append({"label": label, "raw": to_pct(rb), "adj": to_pct(b),
                     "lo": to_pct(b - 1.96 * se), "hi": to_pct(b + 1.96 * se), "p": float(p)})
    rows.sort(key=lambda r: r["adj"], reverse=True)
    return {"rows": rows, "r2": float(full.rsquared), "n": int(full.nobs)}


def build(folder, demo=False):
    posts, p90, daily, foll, demo_df = load(folder)
    notes = {}
    if os.path.exists(os.path.join(folder, "notes.json")):
        with open(os.path.join(folder, "notes.json"), encoding="utf-8") as f:
            notes = json.load(f)

    total_views = posts["views"].sum()
    top_n = max(int(round(len(posts) * 0.1)), 1)
    kpi = {"posts_total": int(len(posts)), "total_views": int(total_views),
           "median_views": float(posts["views"].median()), "median_er": float(posts["er"].median()),
           "p90": float(p90), "viral_n": int(posts["viral"].sum()),
           "top10_share": float(posts["views"].nlargest(top_n).sum() / total_views) if total_views else None,
           "last_post": posts["ts"].max().strftime("%d %b %Y")}
    if foll is not None and not foll.empty:
        foll = foll.sort_values("date")
        kpi["followers"] = int(foll["followers"].iloc[-1])
        kpi["followers_since"] = foll["date"].iloc[0]

    weekly, trend = None, None
    if daily is not None and not daily.empty:
        daily = daily.sort_values("date")
        s = daily.assign(date=pd.to_datetime(daily["date"])).set_index("date")["views"]
        w = s.resample("W-MON", label="left", closed="left").sum()
        weekly = {"week": [x.strftime("%Y-%m-%d") for x in w.index], "views": [int(x) for x in w.values]}
        v30, vprev = daily["views"].tail(30).sum(), daily["views"].iloc[-60:-30].sum()
        trend = {"views_30": int(v30), "delta": pct_change(v30, vprev)}

    has_cat = posts["category"].notna().any()
    has_ct = posts["caption_type"].notna().any()
    by_cat = group_stats(posts, "category") if has_cat else None
    by_ct = group_stats(posts, "caption_type") if has_ct else None
    by_slot = group_stats(posts, "slot", SLOTS)

    heat = posts.groupby(["weekday", "slot"], observed=False)["views"].agg(["median", "count"]).reset_index()
    z = [[None] * len(SLOTS) for _ in range(7)]
    n = [[0] * len(SLOTS) for _ in range(7)]
    for _, r in heat.iterrows():
        i, j = int(r["weekday"]), SLOTS.index(str(r["slot"]))
        n[i][j] = int(r["count"])
        z[i][j] = float(r["median"]) if r["count"] >= HEAT_MIN else None

    # ---- Top posts: observed traits + the analyst's hypothesis ----
    desc, why = notes.get("post_descriptions", {}), notes.get("why_viral", {})
    cards = []
    for r in posts.sort_values("views", ascending=False).head(8).itertuples():
        pid = str(r.id)
        img = f"img/{pid}.jpg" if os.path.exists(os.path.join(ROOT, "docs", "img", f"{pid}.jpg")) else None
        cards.append({"id": pid, "img": img, "views": int(r.views), "er": None if pd.isna(r.er) else float(r.er),
                      "shares": int(r.shares), "date": r.ts.strftime("%b %Y"),
                      "text": r.text if isinstance(r.text, str) else "", "desc": desc.get(pid, ""),
                      "category": r.category or "", "caption_type": r.caption_type or "",
                      "emoji": bool(r.has_emoji), "chars": int(r.text_len), "why": why.get(pid, ""),
                      "link": r.permalink or ""})
    handle = ""
    links = posts["permalink"].dropna().astype(str)
    if len(links):
        m = re.search(r"/@([^/]+)/", links.iloc[0])
        handle = m.group(1) if m else ""
    reg = regression(posts)

    # ---- Findings in three layers: what performs, what holds up, what is consistent ----
    perform, holds, consistent = [], [], []
    if kpi["top10_share"]:
        perform.append(f"Reach is concentrated: the top {top_n} posts (10%) drove <b>{kpi['top10_share']:.0%}</b> "
                       f"of {total_views:,.0f} post views.")
    if by_ct is not None:
        ok = by_ct[~by_ct["low_n"]]
        if len(ok) > 1:
            b, w = ok.iloc[0], ok.iloc[-1]
            perform.append(f"<b>{b['caption_type']}</b> captions have the highest median "
                           f"({b['median_views']:,.0f} views, n={b['posts_n']}); {w['caption_type']} the lowest "
                           f"({w['median_views']:,.0f}, n={w['posts_n']}).")
    if by_cat is not None:
        ok = by_cat[~by_cat["low_n"]]
        if len(ok) > 1:
            b, w = ok.iloc[0], ok.iloc[-1]
            perform.append(f"<b>{b['category']}</b> is the strongest well-sampled theme (median {b['median_views']:,.0f}, "
                           f"n={b['posts_n']}); {w['category']} the weakest ({w['median_views']:,.0f}, n={w['posts_n']}).")
        # Consistency: the "floor" (25th percentile) vs the "upside" (75th percentile) of well-sampled themes
        if len(ok) > 1:
            fl = ok.sort_values("q1", ascending=False)
            up = ok.sort_values("q3", ascending=False)
            consistent.append(f"Highest floor: <b>{fl.iloc[0]['category']}</b>; three in four of its posts reach at least "
                              f"{fl.iloc[0]['q1']:,.0f} views (n={fl.iloc[0]['posts_n']}). Lowest floor: "
                              f"{fl.iloc[-1]['category']} ({fl.iloc[-1]['q1']:,.0f}).")
            consistent.append(f"Biggest upside: <b>{up.iloc[0]['category']}</b>; its top quarter of posts starts at "
                              f"{up.iloc[0]['q3']:,.0f} views, vs {up.iloc[-1]['q3']:,.0f} for {up.iloc[-1]['category']}.")
    quality = []
    if by_ct is not None:
        ok = by_ct[~by_ct["low_n"]]
        if len(ok) > 1:
            reach = ok.iloc[0]
            talk = ok.sort_values("replies_1k", ascending=False).iloc[0]
            share = ok.sort_values("shares_1k", ascending=False).iloc[0]
            if talk["caption_type"] != reach["caption_type"]:
                quality.append(f"Reach and conversation come from different captions: <b>{reach['caption_type']}</b> wins "
                               f"views, but <b>{talk['caption_type']}</b> posts draw the most replies "
                               f"({talk['replies_1k']:.2f} per 1,000 views vs {reach['replies_1k']:.2f}).")
            quality.append(f"Most shared per view: <b>{share['caption_type']}</b> ({share['shares_1k']:.1f} shares per "
                           f"1,000 views, median).")
    if reg:
        for r in reg["rows"]:
            if r["p"] < 0.05:
                holds.append(f"<b>{r['label']}</b>: associated with {r['adj']:+.0f}% views "
                             f"(95% CI {r['lo']:+.0f}% to {r['hi']:+.0f}%).")
        weak = [r["label"].split(" vs ")[0] for r in reg["rows"] if r["p"] >= 0.1]
        if weak:
            holds.append("No clear association: " + "; ".join(w[0] + w[1:].lower() if not w.split()[0] in
                         ("Asian", "Western") else w for w in weak) + ".")

    caveats = [
        "<b>Associations, not causal effects.</b> I chose what to post and when, so unobserved factors (photo quality, "
        "trending topics) can drive both the content choice and its reach. A controlled posting test is the next step.",
        "<b>Caption types and themes are my own manual labels</b>, assigned from the caption text using written rules "
        "(see the R report). A second, blind coder would make them more reliable.",
        "<b>Exposure time can't be separated from page age.</b> All views are measured on the same day, so how long a post "
        "has been online and when it was published are perfectly collinear. Older posts have had longer to collect views, "
        "which works against finding higher reach for newer posts. From Dec 2026 the pipeline stores weekly view snapshots "
        "so future posts can be compared at the same age.",
        f"<b>Small samples.</b> {len(posts)} posts and {int(posts['viral'].sum())} viral posts. Groups under {LOW_N} posts "
        f"are shown lighter and not used for findings; heatmap cells with fewer than {HEAT_MIN} posts are blank.",
    ]
    if by_cat is not None:
        overall = posts["er"].median()
        for _, r in by_cat.iterrows():
            if overall and r["median_er"] >= 3 * overall:
                sub = posts[posts["category"] == r["category"]]
                cols = ["likes", "replies", "reposts", "quotes", "shares"]
                parts, base = sub[cols].sum(), posts[cols].sum()
                main = ((parts / parts.sum()) / (base / base.sum()).replace(0, np.nan)).idxmax()
                ctx = notes.get("category_context", {}).get(r["category"], "")
                caveats.append(f"<b>{r['category']} engagement rate is {r['median_er']:.0%}</b>, driven by unusually "
                               f"many {main} ({parts[main] / parts.sum():.0%} of its engagement vs "
                               f"{base[main] / base.sum():.0%} account-wide). {ctx}")

    payload = {
        "demo_text": "Demo dataset: simulated posts used to test the pipeline, not real account data." if demo else "",
        "source_text": "Simulated demo dataset" if demo else "Real data · Threads API · refreshed weekly",
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "kpi": kpi, "perform": perform, "holds": holds, "consistent": consistent, "quality": quality, "caveats": caveats,
        "tests": notes.get("tests", []), "rec_date": notes.get("recommendations_as_of", ""),
        "revision": notes.get("revision_note", ""),
        "weekly": weekly, "trend": trend,
        "followers": None if foll is None or len(foll) < 2 else foll.to_dict("list"),
        "by_cat": None if by_cat is None else by_cat.to_dict("list"),
        "by_ct": None if by_ct is None else by_ct.to_dict("list"),
        "heat": {"z": z, "n": n, "x": SLOTS, "y": WEEKDAYS},
        "cards": cards, "handle": handle, "reg": reg, "low_n": LOW_N,
        "demographics": None if demo_df is None else demo_df.to_dict("list"),
        "date_range": [posts["ts"].min().strftime("%b %Y"), posts["ts"].max().strftime("%b %Y")],
    }
    with open(os.path.join(ROOT, "dashboard_template.html"), encoding="utf-8") as f:
        html = f.read().replace("/*__DATA__*/null", json.dumps(clean(payload)).replace("</", "<\\/"))
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    out = os.path.join(ROOT, "docs", "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print("Dashboard written to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    build(os.path.join(ROOT, a.data), demo="demo" in a.data)
