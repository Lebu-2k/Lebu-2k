#!/usr/bin/env python3
"""
LabibOS asset compiler.

Regenerates every static SVG used by the profile (boot screen, desktop icons,
window title bars, taskbar buttons, footer). Python 3 standard library only.

    python3 tools/build_assets.py

Edit CONFIG / WINDOWS / DESKTOP / DOCK below, re-run, commit. The System
Monitor graphic is produced separately by tools/system_monitor.py.
"""
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"

# --------------------------------------------------------------------------
# Identity
# --------------------------------------------------------------------------
CONFIG = {
    "os": "LabibOS",
    "version": "1.0",
    "codename": "Undercut",
    "user": "farhan",
    "host": "labibos",
    "owner": "Farhan Labib",
    "tagline": "Compiled at BUET CSE. Runs on algorithms, AI and F1.",
    "welcome": "Welcome, guest. You are browsing Farhan Labib's workspace.",
    "hint": "Open any icon below — every folder is a real directory.",
    "boot": [
        ("", 'LabibOS 1.0 "Undercut" — tty1'),
        ("ok", "Mounted /home/farhan"),
        ("ok", "Loaded module: algorithms"),
        ("ok", "Loaded module: machine-learning"),
        ("ok", "Loaded module: cybersecurity"),
        ("ok", "Loaded module: full-stack"),
        ("ok", "Started dheu.service — ocean analytics"),
        ("ok", "Started pitlane.service — F1 web app"),
        ("ok", "Started rescue-bot.service — CSE 316"),
        ("ok", "Reached target Graphical Desktop"),
        ("", "labibos login: guest (automatic login)"),
    ],
}

# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------
C = {
    "bg0": "#070b12", "bg1": "#0d1320", "bg2": "#131b2b", "bg3": "#1a2436",
    "line": "#263247", "text": "#e6edf3", "muted": "#8b97ab", "dim": "#56627a",
    "teal": "#2dd4bf", "orange": "#ff7a1a", "violet": "#a78bfa", "blue": "#60a5fa",
    "green": "#3fb950", "red": "#f85149", "yellow": "#e3b341",
}
SANS = "'Segoe UI Variable','Segoe UI',system-ui,-apple-system,'Helvetica Neue',Ubuntu,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,'SF Mono','JetBrains Mono',Menlo,Consolas,'Liberation Mono',monospace"

# Folder colour = mount point
MOUNT = {
    "home": ("#2dd4bf", "#14b8a6", "#0f766e"),
    "apps": ("#ffa45c", "#ff7a1a", "#c2410c"),
    "system": ("#c4b5fd", "#a78bfa", "#6d28d9"),
    "etc": ("#93c5fd", "#60a5fa", "#1d4ed8"),
}

# --------------------------------------------------------------------------
# Glyphs: stroke paths drawn in a 20x20 box centred on (0,0)
# --------------------------------------------------------------------------
GLYPHS = {
    "person": '<circle cx="0" cy="-3.2" r="3.4"/><path d="M-6.5 7.5a6.5 5.5 0 0 1 13 0"/>',
    "code": '<path d="M-3.5-5.5-8 0l4.5 5.5M3.5-5.5 8 0l-4.5 5.5M1.8-7-1.8 7"/>',
    "briefcase": '<rect x="-7.5" y="-3.5" width="15" height="11" rx="2"/><path d="M-3-3.5v-2.5h6v2.5M-7.5 1.5h15"/>',
    "cap": '<path d="M-9-2.5 0-7l9 4.5L0 2z"/><path d="M-5-0.5v4.2c3.2 2.6 6.8 2.6 10 0v-4.2M9-2.5v5.5"/>',
    "chip": '<rect x="-5.5" y="-5.5" width="11" height="11" rx="2"/><rect x="-2" y="-2" width="4" height="4" rx=".6"/>'
            '<path d="M-2.5-5.5v-3M2.5-5.5v-3M-2.5 5.5v3M2.5 5.5v3M-5.5-2.5h-3M-5.5 2.5h-3M5.5-2.5h3M5.5 2.5h3"/>',
    "flask": '<path d="M-3-8h6M-1.8-8v5L-7 6a1.6 1.6 0 0 0 1.4 2.4h11.2A1.6 1.6 0 0 0 7 6L1.8-3v-5M-4.6 2.5h9.2"/>',
    "trophy": '<path d="M-5-7.5h10v4.5a5 5 0 0 1-10 0zM-5-5.5h-2.8a2.8 2.8 0 0 0 3.2 4M5-5.5h2.8a2.8 2.8 0 0 1-3.2 4M0 2v4M-4 7.5h8"/>',
    "ribbon": '<circle cx="0" cy="-2.5" r="4.6"/><path d="M-3 1.5-4.5 8.5 0 6.3l4.5 2.2L3 1.5"/>',
    "mail": '<rect x="-8" y="-5.5" width="16" height="11" rx="2"/><path d="M-7.5-4.5 0 1l7.5-5.5"/>',
    "flag": '<path d="M-6 9V-8"/><path d="M-6-7.5h12v8h-12z"/>'
            '<path d="M-6-7.5h3v2.7h-3zM0-7.5h3v2.7H0zM-3-4.8h3v2.6h-3zM3-4.8h3v2.6H3zM-6-2.2h3V.5h-3zM0-2.2h3V.5H0z" fill="currentColor" stroke="none"/>',
    "terminal": '<path d="M-7-4.5-2.5 0-7 4.5M0 5.5h7"/>',
    "monitor": '<path d="M-8 4-3.5-1.5 0 2l3.5-6L8 0"/>',
    "home": '<path d="M-7.5-0.5 0-7l7.5 6.5M-5.5-2.5v9.5h11v-9.5M-1.8 7v-4.5h3.6V7"/>',
    "log": '<path d="M-6-6h12M-6-2h12M-6 2h8M-6 6h10"/>',
    "list": '<path d="M-3-5.5h10M-3 0h10M-3 5.5h10"/><circle cx="-7" cy="-5.5" r=".9"/><circle cx="-7" cy="0" r=".9"/><circle cx="-7" cy="5.5" r=".9"/>',
    "pulse": '<path d="M-9 0h4l2.5-6 4 12 2.5-6h5"/>',
    "grid": '<rect x="-7.5" y="-7.5" width="6.5" height="6.5" rx="1.5"/><rect x="1" y="-7.5" width="6.5" height="6.5" rx="1.5"/>'
            '<rect x="-7.5" y="1" width="6.5" height="6.5" rx="1.5"/><rect x="1" y="1" width="6.5" height="6.5" rx="1.5"/>',
    "branch": '<circle cx="-4" cy="-6" r="2.2"/><circle cx="-4" cy="6.5" r="2.2"/><circle cx="5" cy="-2.5" r="2.2"/>'
              '<path d="M-4-3.8v8.1M5-.3c0 4-9 2.5-9 4.6"/>',
    "warning": '<path d="M0-8 8.5 7h-17z"/><path d="M0-2.5v4M0 4.3v.2"/>',
    "folder": '<path d="M-8-5.5h5.5l2 2H8v10h-16z"/>',
}


def glyph(name, x, y, size, color, width=1.9):
    s = size / 20.0
    return (f'<g transform="translate({x:.2f} {y:.2f}) scale({s:.3f})" fill="none" stroke="{color}" '
            f'stroke-width="{width / s:.2f}" stroke-linecap="round" stroke-linejoin="round" color="{color}">'
            f'{GLYPHS[name]}</g>')


def logo_mark(x, y, size, uid="lm"):
    """Rounded square with an 'L' whose foot turns into a wave."""
    s = size / 64.0
    return f'''<g transform="translate({x} {y}) scale({s:.4f})">
  <defs><linearGradient id="{uid}g" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="{C['teal']}"/><stop offset="1" stop-color="{C['orange']}"/></linearGradient></defs>
  <rect x="1.5" y="1.5" width="61" height="61" rx="16" fill="{C['bg1']}" stroke="url(#{uid}g)" stroke-width="3"/>
  <path d="M20 14v31h6c3.5 0 4.5-5 8-5s4.5 5 8 5 4.5-5 8-5" fill="none" stroke="url(#{uid}g)"
        stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
</g>'''


def svg(w, h, body, title, extra_style=""):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-label="{escape(title)}">\n<title>{escape(title)}</title>\n'
            f'{"<style>" + extra_style + "</style>" if extra_style else ""}\n{body}\n</svg>\n')


def write(rel, content):
    p = ASSETS / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


# --------------------------------------------------------------------------
# Boot screen / desktop wallpaper
# --------------------------------------------------------------------------
def build_boot():
    W, H = 1000, 440
    cfg = CONFIG
    step = 0.28
    lines = []
    for i, (kind, text) in enumerate(cfg["boot"]):
        y = 112 + i * 23
        delay = 0.4 + i * step
        if kind == "ok":
            tag = (f'<tspan fill="{C["dim"]}">[</tspan><tspan fill="{C["green"]}" font-weight="700">  OK  </tspan>'
                   f'<tspan fill="{C["dim"]}">]</tspan> ')
        else:
            tag = ""
        color = C["text"] if kind == "ok" else C["muted"]
        lines.append(f'<text class="b" style="animation-delay:{delay:.2f}s" x="64" y="{y}" '
                     f'font-family="{MONO}" font-size="13.5" fill="{color}" xml:space="preserve">{tag}{escape(text)}</text>')
    done = 0.4 + len(cfg["boot"]) * step + 0.2
    cursor_y = 112 + len(cfg["boot"]) * 23

    waves = []
    for i, (amp, yb, op) in enumerate([(7, 404, .22), (9, 416, .15), (11, 428, .09)]):
        d = f"M0 {yb}"
        x = 0
        while x < W:
            d += f" q25 {-amp} 50 0 t50 0"
            x += 100
        waves.append(f'<path class="w{i}" d="{d}" fill="none" stroke="{C["teal"]}" stroke-opacity="{op}" stroke-width="1.6"/>')

    style = f"""
.b{{opacity:0;animation:in .18s ease-out forwards}}
.cur{{opacity:0;animation:in .18s ease-out {done:.2f}s forwards,blink 1.1s steps(1) {done:.2f}s infinite}}
.id{{opacity:0;animation:rise .9s cubic-bezier(.2,.7,.2,1) {done:.2f}s forwards}}
.id2{{opacity:0;animation:rise .9s cubic-bezier(.2,.7,.2,1) {done + .25:.2f}s forwards}}
.id3{{opacity:0;animation:rise .9s cubic-bezier(.2,.7,.2,1) {done + .5:.2f}s forwards}}
.w0{{animation:drift 9s linear infinite}}.w1{{animation:drift 13s linear infinite reverse}}.w2{{animation:drift 17s linear infinite}}
@keyframes in{{to{{opacity:1}}}}
@keyframes blink{{50%{{opacity:0}}}}
@keyframes rise{{from{{opacity:0;transform:translateY(10px)}}to{{opacity:1;transform:none}}}}
@keyframes drift{{to{{transform:translateX(-100px)}}}}
@media (prefers-reduced-motion:reduce){{.b,.cur,.id,.id2,.id3{{animation:none;opacity:1}}.w0,.w1,.w2{{animation:none}}}}
"""
    body = f'''<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#0a101b"/><stop offset="1" stop-color="{C['bg0']}"/></linearGradient>
  <radialGradient id="glowT" cx=".78" cy=".2" r=".55"><stop offset="0" stop-color="{C['teal']}" stop-opacity=".16"/>
    <stop offset="1" stop-color="{C['teal']}" stop-opacity="0"/></radialGradient>
  <radialGradient id="glowO" cx=".95" cy=".95" r=".5"><stop offset="0" stop-color="{C['orange']}" stop-opacity=".13"/>
    <stop offset="1" stop-color="{C['orange']}" stop-opacity="0"/></radialGradient>
  <pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r="1" fill="#ffffff" fill-opacity=".045"/></pattern>
  <linearGradient id="stripe" x1="0" x2="1"><stop offset="0" stop-color="{C['teal']}"/><stop offset="1" stop-color="{C['orange']}"/></linearGradient>
  <clipPath id="frame"><rect width="{W}" height="{H}" rx="16"/></clipPath>
</defs>
<g clip-path="url(#frame)">
  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <rect width="{W}" height="{H}" fill="url(#dots)"/>
  <rect width="{W}" height="{H}" fill="url(#glowT)"/>
  <rect width="{W}" height="{H}" fill="url(#glowO)"/>
  {"".join(waves)}

  <!-- menu bar -->
  <rect width="{W}" height="34" fill="#060a11" fill-opacity=".85"/>
  <path d="M0 34.5H{W}" stroke="{C['line']}"/>
  {logo_mark(14, 7, 20, "mb")}
  <text x="42" y="22" font-family="{SANS}" font-size="13.5" font-weight="700" fill="{C['text']}">{cfg['os']}</text>
  <text x="112" y="22" font-family="{SANS}" font-size="13" fill="{C['muted']}" xml:space="preserve">Files     Apps     System     Go     Help</text>
  <circle cx="{W - 196}" cy="17" r="4" fill="{C['green']}"/>
  <text x="{W - 186}" y="22" font-family="{SANS}" font-size="13" fill="{C['muted']}">online</text>
  <text x="{W - 20}" y="22" text-anchor="end" font-family="{MONO}" font-size="12.5" fill="{C['muted']}">guest@{cfg['host']}</text>

  <!-- boot console -->
  <rect x="40" y="70" width="440" height="{len(cfg['boot']) * 23 + 64}" rx="12" fill="#05080e" fill-opacity=".72" stroke="{C['line']}"/>
  <circle cx="60" cy="88" r="3.5" fill="{C['dim']}"/><circle cx="73" cy="88" r="3.5" fill="{C['dim']}"/><circle cx="86" cy="88" r="3.5" fill="{C['dim']}"/>
  <text x="460" y="92" text-anchor="end" font-family="{MONO}" font-size="11" fill="{C['dim']}">/var/log/boot.log</text>
  {"".join(lines)}
  <rect class="cur" x="64" y="{cursor_y - 12}" width="8" height="15" fill="{C['teal']}"/>

  <!-- identity -->
  <g class="id">{logo_mark(540, 92, 76, "big")}</g>
  <g class="id">
    <text x="636" y="132" font-family="{SANS}" font-size="50" font-weight="800" fill="{C['text']}" letter-spacing="-1">{cfg['os']}</text>
    <text x="639" y="160" font-family="{MONO}" font-size="14" fill="{C['muted']}">v{cfg['version']} · codename “{cfg['codename']}”</text>
  </g>
  <g class="id2">
    <rect x="540" y="192" width="64" height="3" rx="1.5" fill="url(#stripe)"/>
    <text x="540" y="226" font-family="{SANS}" font-size="17" font-weight="600" fill="{C['text']}">{escape(cfg['owner'])}'s personal operating system</text>
    <text x="540" y="252" font-family="{SANS}" font-size="14.5" fill="{C['muted']}">{escape(cfg['tagline'])}</text>
  </g>
  <g class="id3">
    <rect x="540" y="282" width="420" height="66" rx="12" fill="{C['bg2']}" fill-opacity=".8" stroke="{C['line']}"/>
    <text x="560" y="309" font-family="{SANS}" font-size="14" fill="{C['text']}">{escape(cfg['welcome'])}</text>
    <text x="560" y="332" font-family="{SANS}" font-size="13" fill="{C['muted']}">{escape(cfg['hint'])}</text>
  </g>
</g>
<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="15.5" fill="none" stroke="{C['line']}"/>'''
    write("boot.svg", svg(W, H, body, f"{cfg['os']} {cfg['version']} boot screen — {cfg['owner']}'s personal operating system", style))


# --------------------------------------------------------------------------
# Desktop icons
# --------------------------------------------------------------------------
DESKTOP = [
    # id, label, kind (folder mount or 'app'), glyph
    ("about", "About Me", "home", "person"),
    ("projects", "Projects", "apps", "code"),
    ("skills", "Skills", "system", "chip"),
    ("experience", "Experience", "system", "briefcase"),
    ("education", "Education", "system", "cap"),
    ("research", "Research", "apps", "flask"),
    ("achievements", "Achievements", "system", "trophy"),
    ("certifications", "Certifications", "system", "ribbon"),
    ("interests", "Interests", "home", "flag"),
    ("contact", "Contact", "etc", "mail"),
    ("terminal", "Terminal", "app", "terminal"),
    ("monitor", "System Monitor", "app", "monitor"),
]


def folder_icon(cx, top, mount, g, uid):
    hi, mid, lo = MOUNT[mount]
    x0, w, h = cx - 30, 60, 46
    return f'''<defs><linearGradient id="{uid}f" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="{hi}"/><stop offset="1" stop-color="{mid}"/></linearGradient></defs>
  <path d="M{x0} {top + 6}a5 5 0 0 1 5-5h15l6 6h29a5 5 0 0 1 5 5v6H{x0}z" fill="{lo}"/>
  <rect x="{x0}" y="{top + 12}" width="{w}" height="{h - 8}" rx="6" fill="url(#{uid}f)"/>
  <path d="M{x0 + 6} {top + 12.5}h{w - 12}" stroke="#ffffff" stroke-opacity=".35"/>
  {glyph(g, cx, top + 31, 19, "#0b1220", 2.1)}'''


def app_icon(cx, top, g, uid):
    color = C["teal"] if g == "terminal" else C["orange"]
    x0 = cx - 30
    extra = ""
    if g == "monitor":
        extra = (f'<path d="M{x0 + 8} {top + 44}h44" stroke="{C["line"]}"/>'
                 f'<path d="M{x0 + 8} {top + 36}h44" stroke="{C["line"]}" stroke-dasharray="2 3"/>')
    return f'''<rect x="{x0}" y="{top}" width="60" height="54" rx="10" fill="#05080e" stroke="{C['line']}" stroke-width="1.5"/>
  <path d="M{x0 + 1} {top + 13}h58" stroke="{C['line']}"/>
  <circle cx="{x0 + 8}" cy="{top + 7}" r="2.2" fill="{C['dim']}"/><circle cx="{x0 + 15}" cy="{top + 7}" r="2.2" fill="{C['dim']}"/>
  {extra}{glyph(g, cx, top + 33, 22, color, 2.3)}'''


def build_icons():
    W, H = 120, 118
    for ident, label, kind, g in DESKTOP:
        cx = W / 2
        icon = app_icon(cx, 18, g, ident) if kind == "app" else folder_icon(cx, 16, kind, g, ident)
        body = f'''<rect x=".75" y=".75" width="{W - 1.5}" height="{H - 1.5}" rx="16" fill="{C['bg1']}" stroke="{C['line']}" stroke-width="1.5"/>
  {icon}
  <text x="{cx}" y="96" text-anchor="middle" font-family="{SANS}" font-size="13" font-weight="600" fill="{C['text']}">{escape(label)}</text>'''
        write(f"icons/{ident}.svg", svg(W, H, body, label))


# --------------------------------------------------------------------------
# Taskbar / dock buttons
# --------------------------------------------------------------------------
DOCK = [
    # id, label, glyph, accent
    ("start", "LabibOS", None, None),
    ("desktop", "Desktop", "home", C["teal"]),
    ("projects", "Projects", "code", C["orange"]),
    ("terminal", "Terminal", "terminal", C["teal"]),
    ("monitor", "Monitor", "monitor", C["orange"]),
    ("changelog", "Changelog", "log", C["violet"]),
    ("github", "GitHub", "branch", C["text"]),
    ("contact", "Contact", "mail", C["blue"]),
]


def text_width(s, size):
    return len(s) * size * 0.58


def build_dock():
    H = 40
    for ident, label, g, accent in DOCK:
        tw = text_width(label, 13.5)
        W = int(46 + tw + 16)
        if g is None:
            icon = logo_mark(12, 9, 22, "dk")
            weight = 700
        else:
            icon = glyph(g, 23, 20, 18, accent, 2)
            weight = 600
        body = f'''<rect x=".75" y=".75" width="{W - 1.5}" height="{H - 1.5}" rx="11" fill="{C['bg1']}" stroke="{C['line']}" stroke-width="1.5"/>
  {icon}
  <text x="42" y="25" font-family="{SANS}" font-size="13.5" font-weight="{weight}" fill="{C['text']}">{escape(label)}</text>'''
        write(f"dock/{ident}.svg", svg(W, H, body, label))

    # system tray (not a link)
    label = "online · uptime: since 2023"
    W = int(40 + text_width(label, 12.5) + 10)
    body = f'''<rect x=".75" y=".75" width="{W - 1.5}" height="{H - 1.5}" rx="11" fill="{C['bg0']}" stroke="{C['line']}" stroke-width="1.5"/>
  <circle cx="20" cy="20" r="4.5" fill="{C['green']}"><animate attributeName="opacity" values="1;.35;1" dur="2.4s" repeatCount="indefinite"/></circle>
  <text x="34" y="24.5" font-family="{MONO}" font-size="12.5" fill="{C['muted']}">{escape(label)}</text>'''
    write("dock/tray.svg", svg(W, H, body, "System tray: online, uptime since 2023"))


# --------------------------------------------------------------------------
# Window chrome
# --------------------------------------------------------------------------
WINDOWS = [
    # id, glyph, accent, title, path
    ("status", "pulse", C["green"], "System Status", "/proc/farhan/status"),
    ("terminal", "terminal", C["teal"], "Terminal", "guest@labibos: ~"),
    ("processes", "list", C["orange"], "Processes", "top -u farhan"),
    ("monitor", "monitor", C["orange"], "System Monitor", "github.com/Lebu-2k"),
    ("home", "home", C["teal"], "Home", "/home/farhan"),
    ("about", "person", C["teal"], "about.md", "/home/farhan/about.md"),
    ("interests", "flag", C["teal"], "interests.md", "/home/farhan/interests.md"),
    ("apps", "grid", C["orange"], "Applications", "/apps"),
    ("projects", "code", C["orange"], "Project Explorer", "/apps/projects"),
    ("dheu", "code", C["orange"], "dheu.md", "/apps/projects/dheu.md"),
    ("pitlane", "code", C["orange"], "pitlane.md", "/apps/projects/pitlane.md"),
    ("rescue-bot", "code", C["orange"], "rescue-bot.md", "/apps/projects/rescue-bot.md"),
    ("research", "flask", C["orange"], "Research", "/apps/research"),
    ("system", "chip", C["violet"], "System", "/system"),
    ("skills", "chip", C["violet"], "skills.md", "/system/skills.md"),
    ("education", "cap", C["violet"], "education.md", "/system/education.md"),
    ("experience", "briefcase", C["violet"], "experience.md", "/system/experience.md"),
    ("achievements", "trophy", C["violet"], "achievements.md", "/system/achievements.md"),
    ("certifications", "ribbon", C["violet"], "certifications.md", "/system/certifications.md"),
    ("contact", "mail", C["blue"], "contact.md", "/etc/contact.md"),
    ("changelog", "log", C["violet"], "changelog.md", "/var/log/changelog.md"),
    ("404", "warning", C["red"], "Error", "E404 — no such file or directory"),
]


def build_windows():
    W, H, R = 1000, 46, 12
    for ident, g, accent, title, path in WINDOWS:
        tw = text_width(title, 15) * 0.93
        body = f'''<defs><linearGradient id="s" x1="0" x2="1"><stop offset="0" stop-color="{C['teal']}"/><stop offset="1" stop-color="{C['orange']}"/></linearGradient>
  <clipPath id="c"><path d="M0 {H}V{R}a{R} {R} 0 0 1 {R}-{R}h{W - 2 * R}a{R} {R} 0 0 1 {R} {R}v{H - R}z"/></clipPath></defs>
<g clip-path="url(#c)">
  <rect width="{W}" height="{H}" fill="{C['bg2']}"/>
  <rect width="{W}" height="2.5" fill="url(#s)"/>
  <path d="M0 {H - .5}H{W}" stroke="{C['line']}"/>
</g>
<path d="M.75 {H}V{R}a{R - .75} {R - .75} 0 0 1 {R - .75}-{R - .75}h{W - 2 * R + 1.5}a{R - .75} {R - .75} 0 0 1 {R - .75} {R - .75}V{H}" fill="none" stroke="{C['line']}" stroke-width="1.5"/>
{glyph(g, 26, 24.5, 18, accent, 2)}
<text x="46" y="29.5" font-family="{SANS}" font-size="15" font-weight="700" fill="{C['text']}">{escape(title)}</text>
<text x="{46 + tw + 12}" y="29.5" font-family="{MONO}" font-size="13" fill="{C['muted']}">{escape(path)}</text>
<g stroke="{C['muted']}" stroke-width="1.6" fill="none" stroke-linecap="round">
  <path d="M{W - 112} 24h11"/>
  <rect x="{W - 76}" y="18.5" width="11" height="11" rx="2"/>
  <path d="M{W - 39} 18.5l11 11M{W - 28} 18.5l-11 11" stroke="{C['red']}"/>
</g>'''
        write(f"ui/titlebar-{ident}.svg", svg(W, H, body, f"{title} — {path}"))

    # bottom edge / status bar shared by all windows
    H2 = 30
    body = f'''<clipPath id="c"><path d="M0 0H{W}V{H2 - R}a{R} {R} 0 0 1-{R} {R}H{R}a{R} {R} 0 0 1-{R}-{R}z"/></clipPath>
<g clip-path="url(#c)"><rect width="{W}" height="{H2}" fill="{C['bg1']}"/></g>
<path d="M.75 0V{H2 - R}a{R - .75} {R - .75} 0 0 0 {R - .75} {R - .75}H{W - R}a{R - .75} {R - .75} 0 0 0 {R - .75}-{R - .75}V0" fill="none" stroke="{C['line']}" stroke-width="1.5"/>
<path d="M0 .75H{W}" stroke="{C['line']}" stroke-width="1.5"/>
<circle cx="22" cy="15.5" r="3.5" fill="{C['green']}"/>
<text x="34" y="20" font-family="{MONO}" font-size="12" fill="{C['muted']}">ready</text>
<text x="{W - 20}" y="20" text-anchor="end" font-family="{MONO}" font-size="12" fill="{C['dim']}">{CONFIG['os']} {CONFIG['version']}</text>'''
    write("ui/window-bottom.svg", svg(W, H2, body, "window status bar"))


def build_small():
    # 16px file-explorer glyphs
    for mount in MOUNT:
        hi, mid, lo = MOUNT[mount]
        body = (f'<path d="M1 3.5A1.5 1.5 0 0 1 2.5 2H6l1.5 1.5h6A1.5 1.5 0 0 1 15 5v1H1z" fill="{lo}"/>'
                f'<rect x="1" y="5" width="14" height="9" rx="1.6" fill="{mid}"/>')
        write(f"ui/folder-{mount}.svg", svg(16, 16, body, "folder"))
    body = (f'<path d="M3.5 1.5h6l3 3v10h-9z" fill="{C["bg3"]}" stroke="{C["muted"]}" stroke-linejoin="round"/>'
            f'<path d="M9.5 1.5v3h3M5.5 8h5M5.5 10.5h5M5.5 13h3" fill="none" stroke="{C["muted"]}" stroke-linecap="round"/>')
    write("ui/file.svg", svg(16, 16, body, "file"))
    body = (f'<rect x="1" y="2" width="14" height="12" rx="2.5" fill="#05080e" stroke="{C["muted"]}"/>'
            f'<path d="M4 6l2.5 2L4 10M8 10.5h4" fill="none" stroke="{C["teal"]}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>')
    write("ui/app.svg", svg(16, 16, body, "application"))
    for name, color in (("online", C["green"]), ("pending", C["yellow"]), ("offline", C["dim"])):
        write(f"ui/dot-{name}.svg", svg(10, 10, f'<circle cx="5" cy="5" r="4.5" fill="{color}"/>', name))
    write("ui/logo.svg", svg(64, 64, logo_mark(0, 0, 64, "lg"), f"{CONFIG['os']} logo"))


def build_footer():
    W, H = 1000, 108
    style = """.cur{animation:blink 1.1s steps(1) infinite}@keyframes blink{50%{opacity:0}}
@media (prefers-reduced-motion:reduce){.cur{animation:none}}"""
    p = f'<tspan fill="{C["teal"]}">guest@{CONFIG["host"]}</tspan><tspan fill="{C["muted"]}">:</tspan><tspan fill="{C["blue"]}">~</tspan><tspan fill="{C["muted"]}">$ </tspan>'
    body = f'''<rect x=".75" y=".75" width="{W - 1.5}" height="{H - 1.5}" rx="14" fill="#05080e" stroke="{C['line']}" stroke-width="1.5"/>
<text x="28" y="36" font-family="{MONO}" font-size="14" fill="{C['text']}" xml:space="preserve">{p}exit</text>
<text x="28" y="60" font-family="{MONO}" font-size="14" fill="{C['muted']}">logout — session saved. Thanks for exploring {CONFIG['os']}; see you on the next lap.</text>
<text x="28" y="84" font-family="{MONO}" font-size="14" fill="{C['text']}" xml:space="preserve">{p}</text>
<rect class="cur" x="{28 + 17 * 8.4}" y="72" width="8.5" height="16" fill="{C['teal']}"/>
<g transform="translate({W - 128} 30)">{logo_mark(0, 0, 48, "ft")}</g>
<text x="{W - 74}" y="62" font-family="{SANS}" font-size="13" font-weight="700" fill="{C['muted']}">{CONFIG['os']}</text>'''
    write("footer.svg", svg(W, H, body, "guest@labibos: exit — session closed", style))


if __name__ == "__main__":
    build_boot()
    build_icons()
    build_dock()
    build_windows()
    build_small()
    build_footer()
    n = len(list(ASSETS.rglob("*.svg")))
    print(f"compiled {n} SVG assets into {ASSETS.relative_to(ROOT)}/")
