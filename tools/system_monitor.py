#!/usr/bin/env python3
"""
LabibOS System Monitor.

Pulls public GitHub activity for one user from the GraphQL API and renders
assets/generated/system-monitor.svg in the LabibOS style, plus a plain-text
table inside apps/system-monitor.md (between the monitor:start/end markers).

Run by .github/workflows/system-monitor.yml once a day. Locally:

    GITHUB_TOKEN=... python3 tools/system_monitor.py        # live data
    python3 tools/system_monitor.py --offline                # "awaiting sync" state
    python3 tools/system_monitor.py --demo                   # layout preview only (fake data, never commit)

Standard library only.
"""
import datetime as dt
import json
import os
import re
import sys
import urllib.request
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
OUT_SVG = ROOT / "assets" / "generated" / "system-monitor.svg"
OUT_MD = ROOT / "apps" / "system-monitor.md"
LOGIN = os.environ.get("MONITOR_LOGIN", "Lebu-2k")
# Repositories left out of the language breakdown (comma separated).
EXCLUDE = {s.strip().lower() for s in os.environ.get("MONITOR_EXCLUDE", LOGIN).split(",") if s.strip()}

SANS = "'Segoe UI Variable','Segoe UI',system-ui,-apple-system,'Helvetica Neue',Ubuntu,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,'SF Mono',Menlo,Consolas,'Liberation Mono',monospace"
C = {"bg0": "#070b12", "bg1": "#0d1320", "bg2": "#131b2b", "line": "#263247", "grid": "#1c2638",
     "text": "#e6edf3", "muted": "#8b97ab", "dim": "#56627a", "teal": "#2dd4bf"}
# Categorical series colours, fixed order (validated for the dark surface), then "Other".
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"]
OTHER = "#56627a"

QUERY = """
query($login: String!) {
  user(login: $login) {
    createdAt
    followers { totalCount }
    repositories(ownerAffiliations: OWNER, isFork: false, privacy: PUBLIC, first: 100,
                 orderBy: {field: PUSHED_AT, direction: DESC}) {
      totalCount
      nodes {
        name
        stargazerCount
        languages(first: 10, orderBy: {field: SIZE, direction: DESC}) { edges { size node { name } } }
      }
    }
    contributionsCollection {
      contributionCalendar {
        totalContributions
        weeks { contributionDays { date contributionCount } }
      }
    }
  }
}"""


def fetch(token):
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": QUERY, "variables": {"login": LOGIN}}).encode(),
        headers={"Authorization": f"bearer {token}", "Content-Type": "application/json",
                 "User-Agent": "labibos-system-monitor"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        payload = json.load(r)
    if payload.get("errors"):
        raise SystemExit(f"GraphQL error: {payload['errors']}")
    return payload["data"]["user"]


def summarise(user):
    days = [d for w in user["contributionsCollection"]["contributionCalendar"]["weeks"] for d in w["contributionDays"]]
    days.sort(key=lambda d: d["date"])
    counts = [d["contributionCount"] for d in days]

    # streaks (within the one-year calendar window)
    longest = run = 0
    for c in counts:
        run = run + 1 if c else 0
        longest = max(longest, run)
    current = 0
    i = len(counts) - 1
    if i >= 0 and counts[i] == 0:  # today not counted yet: don't break the streak
        i -= 1
    while i >= 0 and counts[i]:
        current += 1
        i -= 1

    weeks = []
    for w in user["contributionsCollection"]["contributionCalendar"]["weeks"]:
        ds = w["contributionDays"]
        weeks.append((ds[0]["date"], sum(d["contributionCount"] for d in ds)))
    weeks = weeks[-52:]

    langs = {}
    stars = 0
    for repo in user["repositories"]["nodes"]:
        stars += repo["stargazerCount"]
        if repo["name"].lower() in EXCLUDE:
            continue
        for e in repo["languages"]["edges"]:
            langs[e["node"]["name"]] = langs.get(e["node"]["name"], 0) + e["size"]
    total = sum(langs.values()) or 1
    ranked = sorted(langs.items(), key=lambda kv: -kv[1])
    top = [(n, s / total) for n, s in ranked[:len(SERIES)]]
    rest = sum(s for _, s in ranked[len(SERIES):]) / total
    if rest > 0:
        top.append(("Other", rest))

    return {
        "since": user["createdAt"][:4],
        "contributions": user["contributionsCollection"]["contributionCalendar"]["totalContributions"],
        "current_streak": current,
        "longest_streak": longest,
        "repos": user["repositories"]["totalCount"],
        "stars": stars,
        "followers": user["followers"]["totalCount"],
        "weeks": weeks,
        "languages": top,
        "synced": dt.date.today().isoformat(),
    }


def fmt(n):
    return f"{n / 1000:.1f}K" if n >= 10000 else f"{n:,}"


def render(s):
    W, H = 1000, 412
    out = []
    a = out.append

    # ---- stat tiles
    tiles = [("Contributions (1y)", fmt(s["contributions"]) if s else "—"),
             ("Current streak", f'{s["current_streak"]} d' if s else "—"),
             ("Longest streak (1y)", f'{s["longest_streak"]} d' if s else "—"),
             ("Public repositories", fmt(s["repos"]) if s else "—"),
             ("Stars earned", fmt(s["stars"]) if s else "—"),
             ("Followers", fmt(s["followers"]) if s else "—")]
    tw = (W - 40 - 5 * 12) / 6
    for i, (label, value) in enumerate(tiles):
        x = 20 + i * (tw + 12)
        a(f'<rect x="{x:.1f}" y="20" width="{tw:.1f}" height="80" rx="12" fill="{C["bg2"]}" stroke="{C["line"]}"/>')
        a(f'<text x="{x + 14:.1f}" y="46" font-family="{SANS}" font-size="12" fill="{C["muted"]}">{escape(label)}</text>')
        a(f'<text x="{x + 14:.1f}" y="83" font-family="{SANS}" font-size="27" font-weight="650" fill="{C["text"]}">{escape(value)}</text>')

    # ---- activity panel
    px, py, pw, ph = 20, 116, 620, 266
    a(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="12" fill="{C["bg2"]}" stroke="{C["line"]}"/>')
    a(f'<text x="{px + 18}" y="{py + 30}" font-family="{SANS}" font-size="15" font-weight="700" fill="{C["text"]}">Contribution activity</text>')
    a(f'<text x="{px + pw - 18}" y="{py + 30}" text-anchor="end" font-family="{MONO}" font-size="12" fill="{C["muted"]}">weekly total · past 52 weeks</text>')
    gx0, gx1, gy0, gy1 = px + 52, px + pw - 22, py + 56, py + ph - 40
    if s and s["weeks"]:
        vals = [v for _, v in s["weeks"]]
        vmax = max(vals) or 1
        step = 1
        for cand in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000):
            if vmax / cand <= 4:
                step = cand
                break
        top = max(step * ((vmax + step - 1) // step), step)
        for t in range(0, top + 1, step):
            y = gy1 - (gy1 - gy0) * t / top
            a(f'<path d="M{gx0} {y:.1f}H{gx1}" stroke="{C["grid"] if t else C["line"]}"/>')
            a(f'<text x="{gx0 - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="11" fill="{C["dim"]}">{t}</text>')
        n = len(vals)
        xs = [gx0 + (gx1 - gx0) * i / max(n - 1, 1) for i in range(n)]
        ys = [gy1 - (gy1 - gy0) * v / top for v in vals]
        line = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f} {y:.1f}" for i, (x, y) in enumerate(zip(xs, ys)))
        a(f'<path d="{line} L{xs[-1]:.1f} {gy1} L{xs[0]:.1f} {gy1}Z" fill="url(#area)"/>')
        a(f'<path d="{line}" fill="none" stroke="{C["teal"]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        a(f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="4.5" fill="{C["teal"]}" stroke="{C["bg2"]}" stroke-width="2"/>')
        last_month = None
        shown = 0
        for i, (d, _) in enumerate(s["weeks"]):
            m = d[:7]
            if m != last_month:
                last_month = m
                if i > 0 and shown % 2 == 0 and xs[i] < gx1 - 20:
                    label = dt.date.fromisoformat(d).strftime("%b")
                    a(f'<text x="{xs[i]:.1f}" y="{gy1 + 22}" text-anchor="middle" font-family="{MONO}" font-size="11" fill="{C["dim"]}">{label}</text>')
                shown += 1
    else:
        for t in range(4):
            y = gy0 + (gy1 - gy0) * t / 3
            a(f'<path d="M{gx0} {y:.1f}H{gx1}" stroke="{C["grid"]}"/>')
        a(f'<text x="{(gx0 + gx1) / 2}" y="{(gy0 + gy1) / 2 - 4}" text-anchor="middle" font-family="{MONO}" font-size="14" fill="{C["muted"]}">sensor offline — awaiting first sync</text>')
        a(f'<text x="{(gx0 + gx1) / 2}" y="{(gy0 + gy1) / 2 + 20}" text-anchor="middle" font-family="{MONO}" font-size="12" fill="{C["dim"]}">run the “System Monitor” workflow in the Actions tab</text>')

    # ---- languages panel
    lx, lw = 656, 324
    a(f'<rect x="{lx}" y="{py}" width="{lw}" height="{ph}" rx="12" fill="{C["bg2"]}" stroke="{C["line"]}"/>')
    a(f'<text x="{lx + 18}" y="{py + 30}" font-family="{SANS}" font-size="15" font-weight="700" fill="{C["text"]}">Languages</text>')
    a(f'<text x="{lx + lw - 18}" y="{py + 30}" text-anchor="end" font-family="{MONO}" font-size="12" fill="{C["muted"]}">share of code</text>')
    bx0, bx1, by = lx + 18, lx + lw - 18, py + 52
    if s and s["languages"]:
        a(f'<clipPath id="bar"><rect x="{bx0}" y="{by}" width="{bx1 - bx0}" height="8" rx="4"/></clipPath><g clip-path="url(#bar)">')
        x = bx0
        langs = s["languages"]
        for i, (name, share) in enumerate(langs):
            color = OTHER if name == "Other" else SERIES[i]
            w = (bx1 - bx0) * share
            gap = 2 if i < len(langs) - 1 else 0
            if w - gap > 0:
                a(f'<rect x="{x:.1f}" y="{by}" width="{max(w - gap, .5):.1f}" height="8" fill="{color}"/>')
            x += w
        a('</g>')
        for i, (name, share) in enumerate(langs):
            color = OTHER if name == "Other" else SERIES[i]
            y = by + 40 + i * 27
            a(f'<rect x="{bx0}" y="{y - 10}" width="10" height="10" rx="3" fill="{color}"/>')
            a(f'<text x="{bx0 + 20}" y="{y}" font-family="{SANS}" font-size="13.5" fill="{C["text"]}">{escape(name)}</text>')
            a(f'<text x="{bx1}" y="{y}" text-anchor="end" font-family="{MONO}" font-size="12.5" fill="{C["muted"]}">{share * 100:.1f}%</text>')
    else:
        a(f'<rect x="{bx0}" y="{by}" width="{bx1 - bx0}" height="8" rx="4" fill="{C["grid"]}"/>')
        a(f'<text x="{(bx0 + bx1) / 2}" y="{py + 150}" text-anchor="middle" font-family="{MONO}" font-size="12" fill="{C["dim"]}">no data yet</text>')

    foot = (f'synced {s["synced"]} · public activity only · source: GitHub GraphQL API' if s
            else 'not synced yet · public activity only · source: GitHub GraphQL API')
    a(f'<text x="{W - 20}" y="{H - 8}" text-anchor="end" font-family="{MONO}" font-size="11.5" fill="{C["dim"]}">{escape(foot)}</text>')
    a(f'<text x="20" y="{H - 8}" font-family="{MONO}" font-size="11.5" fill="{C["dim"]}">user: {escape(LOGIN)}</text>')

    title = f"System Monitor: GitHub activity for {LOGIN}"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{escape(title)}">\n'
            f'<title>{escape(title)}</title>\n<defs><linearGradient id="area" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="{C["teal"]}" stop-opacity=".32"/><stop offset="1" stop-color="{C["teal"]}" stop-opacity="0"/></linearGradient></defs>\n'
            f'<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="14" fill="{C["bg1"]}" stroke="{C["line"]}"/>\n'
            + "\n".join(out) + "\n</svg>\n")


def table_md(s):
    if not s:
        return "_Sensors offline: no sync has run yet._"
    rows = [
        "| sensor | reading |", "|---|---|",
        f"| contributions, past year | {s['contributions']:,} |",
        f"| current streak | {s['current_streak']} days |",
        f"| longest streak, past year | {s['longest_streak']} days |",
        f"| public repositories | {s['repos']} |",
        f"| stars earned | {s['stars']} |",
        f"| followers | {s['followers']} |",
    ]
    if s["languages"]:
        rows += ["", "| language | share of code |", "|---|---|"]
        rows += [f"| {n} | {p * 100:.1f}% |" for n, p in s["languages"]]
    rows += ["", f"<sub>Last sync: {s['synced']} (UTC), public data only.</sub>"]
    return "\n".join(rows)


def update_md(s):
    if not OUT_MD.exists():
        return
    text = OUT_MD.read_text(encoding="utf-8")
    new = re.sub(r"(<!-- monitor:start -->\n).*?(\n<!-- monitor:end -->)",
                 lambda m: m.group(1) + table_md(s) + m.group(2), text, flags=re.S)
    OUT_MD.write_text(new, encoding="utf-8")


def demo():
    import random
    random.seed(7)
    start = dt.date.today() - dt.timedelta(days=364)
    weeks = [((start + dt.timedelta(weeks=i)).isoformat(), random.choice([0, 2, 5, 9, 14, 3, 7, 21])) for i in range(52)]
    return {"since": "2023", "contributions": 412, "current_streak": 4, "longest_streak": 17, "repos": 3,
            "stars": 2, "followers": 12, "weeks": weeks, "synced": dt.date.today().isoformat(),
            "languages": [("C", .46), ("HTML", .31), ("Python", .12), ("JavaScript", .07), ("Other", .04)]}


if __name__ == "__main__":
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    if "--demo" in sys.argv:
        # Preview only: writes to stdout path given, never to the committed asset.
        target = Path(sys.argv[sys.argv.index("--demo") + 1]) if len(sys.argv) > sys.argv.index("--demo") + 1 else Path("monitor-demo.svg")
        target.write_text(render(demo()), encoding="utf-8")
        print(f"demo written to {target}")
        sys.exit(0)
    stats = None
    if "--offline" not in sys.argv:
        token = os.environ.get("GITHUB_TOKEN")
        if not token:
            raise SystemExit("GITHUB_TOKEN is not set (use --offline for the placeholder state)")
        stats = summarise(fetch(token))
    OUT_SVG.write_text(render(stats), encoding="utf-8")
    update_md(stats)
    print(f"wrote {OUT_SVG.relative_to(ROOT)}" + (f" ({stats['contributions']} contributions)" if stats else " (offline)"))
