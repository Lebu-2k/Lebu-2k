# LabibOS administrator's guide

How to keep the profile up to date. Nothing here needs installing beyond Python 3.

## Filesystem map

| path | what it is | edit it when… |
|---|---|---|
| `README.md` | The desktop (what the GitHub profile shows) | a project, status or focus changes |
| `home/farhan/about.md` | Bio, written as a man page | your bio or goals change |
| `home/farhan/interests.md` | Tech and off-duty interests | you want to update games, anime or F1 |
| `apps/projects/` | Project Explorer (`README.md`) plus one file per project | you start or ship a project |
| `apps/research/README.md` | Research interests, explorations, publications | you publish or start something |
| `apps/terminal.md` | Recorded terminal session | projects or facts change |
| `apps/system-monitor.md` | GitHub stats (graphic plus text table, auto-updated) | rarely: it's generated |
| `system/*.md` | Skills, education, experience, achievements, certifications | something new happens |
| `etc/contact.md` | Contact channels | you add a public contact |
| `etc/os-release` | OS identity (a joke file in the real format) | rarely |
| `var/log/changelog.md` | Development journey, newest first | anything ships, wins or starts |
| `404.md` | Target for links that aren't public yet | never |
| `assets/` | Generated SVGs: **don't hand-edit**, re-run the builder | — |

## Filling in placeholders

Every unknown is marked `<kbd>TBD</kbd>` and most have an HTML comment explaining what goes there.

```bash
grep -rn "TBD" --include=*.md .
```

To link a project that is currently a stub, replace `<kbd>TBD</kbd> · not public yet ([why this link is a stub](../../404.md))` with the real URL.

## Adding a project

1. Copy `apps/projects/dheu.md` to `apps/projects/<name>.md` and fill it in.
2. Add a row to the right category in `apps/projects/README.md`.
3. If it's active, add it to the Processes table in `README.md`, to `ps -u farhan` in `apps/terminal.md`, and to the **Running** line of the neofetch block in `README.md`.
4. Add a line to `var/log/changelog.md`.
5. For a new title bar, add an entry to `WINDOWS` in `tools/build_assets.py` and rebuild.

## Rebuilding the graphics

```bash
python3 tools/build_assets.py
```

Edit `CONFIG` (name, tagline, boot log), `DESKTOP` (icons), `DOCK` (taskbar) or `WINDOWS` (title bars) at the top of the script. Colours live in `C` and `MOUNT`.

## System Monitor

`.github/workflows/system-monitor.yml` runs `tools/system_monitor.py` daily and commits the refreshed `assets/generated/system-monitor.svg` and the table in `apps/system-monitor.md`. It uses the built-in `GITHUB_TOKEN`, so it needs no secrets and reads public data only.

- First run: **Actions → System Monitor → Run workflow** (it also runs automatically when the script changes on `main`).
- If the workflow can't push, enable **Settings → Actions → General → Workflow permissions → Read and write**.
- To leave a repository out of the language breakdown, set `MONITOR_EXCLUDE` in the workflow (comma-separated, e.g. `Lebu-2k,some-repo`).
- Preview the layout locally with fake numbers (writes outside the repo; never commit it):

  ```bash
  python3 tools/system_monitor.py --demo /tmp/monitor-demo.svg
  ```
