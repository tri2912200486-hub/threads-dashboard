"""
build_dashboard.py — Turn the CSVs in ./data into a self-contained dashboard at ./docs/index.html
(GitHub Pages can serve the /docs folder directly).

Usage:
  python build_dashboard.py                    # uses ./data
  python build_dashboard.py --data data_demo   # uses demo data, adds a "DEMO DATA" banner
"""
import argparse
import json
import os
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
LOCAL_TZ = "Asia/Ho_Chi_Minh"  # the audience's time zone - posting-time analysis uses it
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SLOTS = ["00-06", "06-09", "09-12", "12-15", "15-18", "18-21", "21-24"]
SLOT_EDGES = [0, 6, 9, 12, 15, 18, 21, 24]
MIN_POSTS = 3  # groups with fewer posts are hidden (too noisy to compare)
LOW_N = 8      # groups below this are flagged as low-sample and excluded from findings
HEAT_MIN = 2   # heatmap cells need at least this many posts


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
    posts["er"] = np.where(posts["views"] > 0, posts["engagement"] / posts["views"], np.nan)
    posts["weekday"] = posts["ts"].dt.dayofweek
    posts["slot"] = pd.cut(posts["ts"].dt.hour, SLOT_EDGES, right=False, labels=SLOTS)
    text = posts["text"].fillna("")
    posts["text_len"] = text.str.len()
    posts["has_question"] = text.str.contains(r"\?")
    posts["has_emoji"] = text.str.contains(r"[\U0001F300-\U0001FAFF\u2764]")
    posts["format"] = posts["media_type"].replace({
        "TEXT_POST": "Text", "IMAGE": "Image", "VIDEO": "Video",
        "CAROUSEL_ALBUM": "Carousel", "AUDIO": "Audio"}).fillna("Other")

    # Caption style: posts with "★" detail lines (name / address / price) vs short emotional hooks
    posts["style"] = np.where(text.str.contains("★"), "Info card (★ details)", "Short hook")

    tags = read(folder, "tags.csv", dtype=str, sep=None, engine="python", keep_default_na=False)  # sep=None: accepts "," or ";" (Excel re-saves)
    if tags is not None:
        tags.columns = [c.strip().strip('"') for c in tags.columns]
    if tags is not None and tags["category"].fillna("").str.strip().ne("").any():
        posts = posts.merge(tags[["id", "category"]], on="id", how="left")
        posts["category"] = posts["category"].fillna("").str.strip().replace("", "Untagged")
    else:
        posts["category"] = None

    # "Viral" = top 10% of posts by views (relative to this account, so it scales with the page)
    p90 = posts["views"].quantile(0.9)
    posts["viral"] = posts["views"] >= p90
    return posts, p90, read(folder, "daily_views.csv"), read(folder, "followers_history.csv"), read(folder, "demographics.csv")


def group_stats(posts, col, order=None):
    g = posts.groupby(col, observed=True).agg(posts_n=("id", "count"), median_views=("views", "median"),
                                              median_er=("er", "median"), viral_rate=("viral", "mean")).reset_index()
    g = g[g["posts_n"] >= MIN_POSTS].copy()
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
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else float(o)
    return o


def pct_change(a, b):
    return None if not b else (a - b) / b


def regression(posts):
    """Same model as analysis/threads_regression.Rmd: OLS on log(views), HC3 robust SEs.
    Returns raw (one variable at a time) vs controlled effects as view multipliers."""
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return None
    if posts["category"].isna().all() or len(posts) < 40:
        return None
    d = posts.copy()
    main = ["Western Food", "Asian Food", "Café & Brunch", "Matcha & Tea", "Dessert & Bakery"]
    d["theme"] = d["category"].where(d["category"].isin(main), "Other")
    if "Matcha & Tea" not in set(d["theme"]):
        return None
    d["western"] = (d["theme"] == "Western Food").astype(int)
    d["hook"] = (d["style"] == "Short hook").astype(int)
    d["emoji"] = d["has_emoji"].astype(int)
    d["prime"] = d["ts"].dt.hour.between(18, 20).astype(int)
    d["months"] = (d["ts"] - d["ts"].min()).dt.total_seconds() / 86400 / 30.4
    d["log_views"] = np.log(d["views"].clip(lower=1))
    full = smf.ols('log_views ~ C(theme, Treatment("Matcha & Tea")) + hook + emoji + prime + months', d).fit(cov_type="HC3")
    rows = []
    spec = [("emoji", "emoji", "Emotional tone (emoji)"),
            ("western", 'C(theme, Treatment("Matcha & Tea"))[T.Western Food]', "Western Food vs Matcha & Tea"),
            ("hook", "hook", "Short-hook caption"),
            ("prime", "prime", "Posting 18–21h"),
            ("months", "months", "Each month of page age")]
    for raw_var, term, label in spec:
        if term not in full.params:
            continue
        if raw_var == "western":
            raw = smf.ols('log_views ~ C(theme, Treatment("Matcha & Tea"))', d).fit(cov_type="HC3")
            rb = raw.params[term]
        else:
            raw = smf.ols(f"log_views ~ {raw_var}", d).fit(cov_type="HC3")
            rb = raw.params[raw_var]
        b, se, p = full.params[term], full.bse[term], full.pvalues[term]
        rows.append({"label": label, "raw": float(np.exp(rb)), "ctrl": float(np.exp(b)),
                     "lo": float(np.exp(b - 1.96 * se)), "hi": float(np.exp(b + 1.96 * se)), "p": float(p)})
    return {"rows": rows, "r2": float(full.rsquared), "n": int(full.nobs)}


def build(folder, demo=False):
    posts, p90, daily, foll, demo_df = load(folder)
    now = pd.Timestamp.now(tz=LOCAL_TZ)
    notes = {}
    if os.path.exists(os.path.join(folder, "notes.json")):
        with open(os.path.join(folder, "notes.json"), encoding="utf-8") as f:
            notes = json.load(f)

    # ---- Headline KPIs: whole-period numbers (stable, not hostage to a quiet month) ----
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
        kpi["followers_delta"] = int(foll["followers"].iloc[-1] - foll["followers"].iloc[0]) if len(foll) > 1 else None
        kpi["followers_since"] = foll["date"].iloc[0]

    # Recent trend goes next to the views chart, not in the headline
    weekly, trend = None, None
    if daily is not None and not daily.empty:
        daily = daily.sort_values("date")
        d = daily.assign(date=pd.to_datetime(daily["date"])).set_index("date")["views"]
        w = d.resample("W-MON", label="left", closed="left").sum()
        weekly = {"week": [x.strftime("%Y-%m-%d") for x in w.index], "views": [int(v) for v in w.values]}
        v30, vprev = daily["views"].tail(30).sum(), daily["views"].iloc[-60:-30].sum()
        trend = {"views_30": int(v30), "delta": pct_change(v30, vprev)}

    by_format = group_stats(posts, "format")
    format_title = "Median views by format"
    if len(by_format) < 2:  # e.g. almost every post is a carousel -> compare caption style instead
        by_format = group_stats(posts, "style").rename(columns={"style": "format"})
        format_title = "Median views by caption style"
    by_cat = group_stats(posts, "category") if posts["category"].notna().any() else None
    by_slot = group_stats(posts, "slot", SLOTS)

    heat = posts.groupby(["weekday", "slot"], observed=False)["views"].agg(["median", "count"]).reset_index()
    z = [[None] * len(SLOTS) for _ in range(7)]
    n = [[0] * len(SLOTS) for _ in range(7)]
    for _, r in heat.iterrows():
        i, j = int(r["weekday"]), SLOTS.index(str(r["slot"]))
        n[i][j] = int(r["count"])
        z[i][j] = float(r["median"]) if r["count"] >= HEAT_MIN else None  # hide cells too thin to read

    def profile(d):
        return {"Posts": int(len(d)), "Median views": float(d["views"].median()),
                "Median engagement rate": float(d["er"].median()),
                "Median caption length (chars)": float(d["text_len"].median()),
                "Share using emoji": float(d["has_emoji"].mean()),
                "Share asking a question": float(d["has_question"].mean())}
    viral_cmp = {"viral": profile(posts[posts["viral"]]), "other": profile(posts[~posts["viral"]])}

    desc = notes.get("post_descriptions", {})
    top = posts.sort_values("views", ascending=False).head(10)
    top_rows = [{"date": r.ts.strftime("%Y-%m-%d"), "desc": desc.get(str(r.id), ""),
                 "text": (r.text if isinstance(r.text, str) else "")[:120],
                 "category": r.category or "", "views": int(r.views),
                 "er": None if pd.isna(r.er) else float(r.er), "link": r.permalink or ""} for r in top.itertuples()]


    # ---- Viral wall: cards for the top posts, with thumbnails and the analyst's read ----
    why, hooks = notes.get("why_viral", {}), notes.get("hook_types", {})
    cards = []
    for r in posts.sort_values("views", ascending=False).head(8).itertuples():
        pid = str(r.id)
        img = f"img/{pid}.jpg" if os.path.exists(os.path.join(ROOT, "docs", "img", f"{pid}.jpg")) else None
        cards.append({"id": pid, "img": img, "views": int(r.views), "er": None if pd.isna(r.er) else float(r.er),
                      "shares": int(r.shares), "replies": int(r.replies), "date": r.ts.strftime("%b %Y"),
                      "text": r.text if isinstance(r.text, str) else "", "desc": desc.get(pid, ""),
                      "category": r.category or "", "hook": hooks.get(pid, ""), "why": why.get(pid, ""),
                      "link": r.permalink or ""})
    handle = ""
    links = posts["permalink"].dropna().astype(str)
    if len(links):
        m = re.search(r"/@([^/]+)/", links.iloc[0])
        handle = m.group(1) if m else ""
    reg = regression(posts)

    # ---- Key findings (auto, every claim carries its sample size) ----
    findings = []
    if kpi["top10_share"]:
        findings.append(f"Reach is extremely concentrated: the top {top_n} posts (10%) generated "
                        f"<b>{kpi['top10_share']:.0%}</b> of all {total_views:,.0f} post views.")
    if by_cat is not None:
        cats = by_cat[(by_cat["category"] != "Untagged") & (by_cat["posts_n"] >= LOW_N)]
        if len(cats) > 1:
            b, w = cats.iloc[0], cats.iloc[-1]
            findings.append(f"<b>{b['category']}</b> is the strongest theme (median {b['median_views']:,.0f} views, "
                            f"n={b['posts_n']}), {b['median_views'] / max(w['median_views'], 1):.1f}× the weakest well-sampled theme, "
                            f"{w['category']} (n={w['posts_n']}).")
        vc = posts[posts["viral"]]["category"].value_counts()
        if len(vc):
            top2 = vc.head(2)
            findings.append(f"{top2.sum()} of {int(posts['viral'].sum())} viral posts come from "
                            f"{' and '.join(top2.index)}.")
    if len(by_format) > 1:
        b, w = by_format.iloc[0], by_format.iloc[-1]
        findings.append(f"<b>{b['format']}</b> captions: median {b['median_views']:,.0f} views (n={b['posts_n']}) vs "
                        f"{w['median_views']:,.0f} for {w['format']} (n={w['posts_n']}); "
                        f"{b['viral_rate']:.0%} vs {w['viral_rate']:.0%} reach the viral tier.")
    vl, ol = viral_cmp["viral"]["Median caption length (chars)"], viral_cmp["other"]["Median caption length (chars)"]
    ve, oe = viral_cmp["viral"]["Share using emoji"], viral_cmp["other"]["Share using emoji"]
    if ol and vl / ol <= 0.6:
        findings.append(f"Viral posts have short captions (median {vl:.0f} vs {ol:.0f} characters) and "
                        f"{ve:.0%} use emoji (vs {oe:.0%}).")
    if len(by_slot):
        s = by_slot[by_slot["posts_n"] >= LOW_N].sort_values("median_views", ascending=False)
        if len(s):
            s = s.iloc[0]
            findings.append(f"Best tested posting window: <b>{s['slot']}h</b> Vietnam time "
                            f"(median {s['median_views']:,.0f} views, n={s['posts_n']}).")

    # ---- Caveats (auto-detected) ----
    caveats = []
    if posts["style"].nunique() == 2:
        g = posts.groupby("style")["ts"].agg(["min", "max"])
        lo, hi = g["min"].max(), g["max"].min()
        ov = posts[(posts["ts"] >= lo) & (posts["ts"] <= hi)]
        m = ov.groupby("style")["views"].agg(["median", "count"])
        if len(m) == 2 and m["count"].min() >= 5:
            caveats.append(
                f"<b>Timing confound in caption style.</b> Info-card posts are mostly older, from when the page was smaller. "
                f"Comparing only the period when both styles were used ({lo:%b %Y}–{hi:%b %Y}): "
                + ", ".join(f"{k} median {v['median']:,.0f} (n={int(v['count'])})" for k, v in m.iterrows())
                + f". The typical-post gap shrinks to {m['median'].max() / max(m['median'].min(), 1):.1f}×, so the caption effect "
                  "shows up mainly in <i>viral outliers</i>, not in typical posts.")
    if by_cat is not None:
        overall = posts["er"].median()
        for _, r in by_cat.iterrows():
            if overall and r["median_er"] >= 3 * overall:
                sub = posts[posts["category"] == r["category"]]
                cols = ["likes", "replies", "reposts", "quotes", "shares"]
                parts, base = sub[cols].sum(), posts[cols].sum()
                main = ((parts / parts.sum()) / (base / base.sum()).replace(0, np.nan)).idxmax()  # most over-represented
                ctx = notes.get("category_context", {}).get(r["category"], "")
                caveats.append(f"<b>{r['category']} engagement rate is {r['median_er']:.0%}</b> "
                               f"({r['median_er'] / overall:.0f}× the account median), driven by unusually many {main} "
                               f"({parts[main] / parts.sum():.0%} of its engagement vs {base[main] / base.sum():.0%} account-wide). {ctx}")
    caveats.append(f"Groups with fewer than {MIN_POSTS} posts are hidden; groups with fewer than {LOW_N} are shown in a lighter "
                   f"color and are not used for findings. Heatmap cells with fewer than {HEAT_MIN} posts are blank.")
    caveats.append("Observational data: these are associations, not causal effects. A controlled posting test is the next step.")

    payload = {
        "demo": demo, "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "kpi": kpi, "findings": findings, "caveats": caveats,
        "recommendations": notes.get("recommendations", []), "rec_date": notes.get("recommendations_as_of", ""),
        "weekly": weekly, "trend": trend,
        "followers": None if foll is None or len(foll) < 2 else foll.to_dict("list"),
        "by_format": by_format.to_dict("list"), "format_title": format_title,
        "by_cat": None if by_cat is None else by_cat.to_dict("list"),
        "heat": {"z": z, "n": n, "x": SLOTS, "y": WEEKDAYS},
        "viral_cmp": viral_cmp, "top": top_rows, "cards": cards, "handle": handle, "reg": reg, "low_n": LOW_N, "heat_min": HEAT_MIN,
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
