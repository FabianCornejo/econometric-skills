"""
The doctor and workspace.py after Claude Code moved the skills an account uploads in the Claude app (v2.11.3).

Seen on a notebook with Claude Code 2.1.336 and 2.1.337 (2026-12-05): the uploaded skills became plugins of the
account's "My Uploads" marketplace, in plugins/synced/<orgId>_<id>/<name>[~gN]/skills/<name>/, one folder per
generation, the current one with <name>[~gN].meta.json next to it; skills/synced/<orgId>_<id>/ kept the built-in
skills only; the folder of an account no longer signed in stayed in the old layout; and `claude plugin list --json`
gave the copy as "econometrics@synced", shadowed by the installed plugin. Until v2.11.2 the doctor did not see the
signed-in account's copy, reported the other account's as the Claude app copy, counted the other account's skills
(a prepared folder came out as crowded) and counted the shadowed entry as an enabled plugin.

The folders and the JSON entries below copy the shapes seen that day (ids and paths made up):
  1. setup_env._synced_plugin_copies: which generation counts;
  2. setup_env.signed_in_synced, both sides;
  3. skill_copies and skill_listing on the notebook's shape;
  4. doctor end to end: the copy that is not loaded, the text of the To do item and of the printed line;
  5. a folder prepared by workspace.py (its settings come from workspace_settings itself);
  6. only the synced copy, no plugin: nothing is said to be "not loaded";
  7. workspace_settings: the synced copy next to the plugin is turned off, a second run gives the same file, and
     with no plugin the synced copy stays (or comes back) on;
  8. folder_settings: the skill is off only when no econometrics@ entry is on.

Run from the repository root:  python3 tests/test_setup_env_synced.py
Needs: the standard library only.
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401  (Windows-safe console output, see econometrics/scripts/_console.py)
import setup_env as se  # noqa: E402
import workspace as ws  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, info if not cond else "")


ME = "3f2a9c41-7b5e-4d10-9a6c-0e8f21b4c7d3"            # made-up UUIDs in the notebook's shape
ME_ID = "5c8e1d22-a940-4f3b-b6d7-91e0f4a2c815"
OTHER = "9b7d4e60-2c1a-4e8f-8d35-6a0b9c2e1f47"
OTHER_ID = "d14f7a83-6e2b-4c90-a5d1-3b8e0f6c9a12"
AUTH = {"loggedIn": True, "authMethod": "claude.ai", "email": "user@example.com", "orgId": ME, "orgName": "Org A",
        "subscriptionType": "max", "planTier": "max_5x"}
CLAUDE = lambda n: "/bin/claude" if n == "claude" else None     # noqa: E731
META = {"server_plugin_id": "plugin_01Xf", "marketplace_name": "My Uploads", "installation_preference": "available",
        "marketplace_kind": "account_uploads"}
BUILT_IN = ("docx", "pdf", "xlsx")
tmp = Path(tempfile.mkdtemp())


def runner(auth=AUTH, plugins="[]"):
    def run(cmd, timeout):
        if cmd[1:3] == ["auth", "status"]:
            return 0, auth if isinstance(auth, str) else json.dumps(auth)
        if cmd[1:4] == ["plugin", "list", "--json"]:
            return 0, plugins if isinstance(plugins, str) else json.dumps(plugins)
        return 0, ""
    return run


def write_copy(folder: Path, version: str):
    (folder / "scripts").mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text("---\nname: econometrics\n---\n", encoding="utf-8")
    (folder / "scripts" / "reporting.py").write_text(f'SKILL_VERSION = "{version}"\n', encoding="utf-8")


def skill(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text("x", encoding="utf-8")


def generation(acct: Path, name: str, version: str, meta: bool):
    """One generation of the skill synced as a plugin: <acct>/<name>/skills/econometrics, with or without meta.json."""
    write_copy(acct / name / "skills" / "econometrics", version)
    (acct / name / ".claude-plugin").mkdir(parents=True, exist_ok=True)
    (acct / name / ".claude-plugin" / "plugin.json").write_text('{"name": "econometrics"}', encoding="utf-8")
    if meta:
        (acct / f"{name}.meta.json").write_text(json.dumps(META), encoding="utf-8")


def notebook(root: Path, plugin: bool = True) -> Path:
    """The notebook's .claude: the plugin 2.11.2 (optional), the signed-in account with built-in skills in skills/synced
    and its copy of this skill in plugins/synced (an old generation 2.8.1 without meta.json, the current one 2.8.2
    with it, another uploaded skill), and the other account's folder in the old layout (this skill 2.11.0 + 4)."""
    cdir = root / ".claude"
    if plugin:
        cache = cdir / "plugins" / "cache" / se.MARKETPLACE / "econometrics" / "2.11.2"
        write_copy(cache, "2.11.2")
        skill(cache / "statistics")
        (cdir / "plugins" / "installed_plugins.json").write_text(json.dumps(
            {"version": 2, "plugins": {se.PLUGIN_ID: [{"scope": "user", "installPath": str(cache),
                                                        "version": "2.11.2"}]}}), encoding="utf-8")
    for b in BUILT_IN:
        skill(cdir / "skills" / "synced" / f"{ME}_{ME_ID}" / b)
    old = cdir / "skills" / "synced" / f"{OTHER}_{OTHER_ID}"
    write_copy(old / "econometrics", "2.11.0")
    for k in range(4):
        skill(old / f"corp{k}")
    acct = cdir / "plugins" / "synced" / f"{ME}_{ME_ID}"
    generation(acct, "econometrics", "2.8.1", meta=False)
    generation(acct, "econometrics~g2", "2.8.2", meta=True)
    skill(acct / "xl-fund-model~g2" / "skills" / "xl-fund-model")
    (acct / "xl-fund-model~g2.meta.json").write_text(json.dumps(META), encoding="utf-8")
    (acct / "manifest.json").write_text("{}", encoding="utf-8")
    return cdir


def listing(cdir: Path, where: str = "user", plugin: bool = True) -> list:
    """`claude plugin list --json` as seen on the notebook. where: "user" (the synced copy shadowed by the plugin),
    "folder" (run in a folder that turns the synced copy off: enabled false, installPath filled in, no note)."""
    acct = cdir / "plugins" / "synced" / f"{ME}_{ME_ID}"
    out = []
    if plugin:
        out.append({"id": se.PLUGIN_ID, "version": "2.11.2", "scope": "user", "enabled": True,
                    "installPath": str(cdir / "plugins" / "cache" / se.MARKETPLACE / "econometrics" / "2.11.2"),
                    "projectEnabled": False})
    if plugin and where == "user":
        out.append({"id": "econometrics@synced", "version": "unknown", "scope": "synced", "enabled": True,
                    "installPath": "", "notes": ['"econometrics@synced" from claude.ai not loaded'],
                    "noteDetails": [{"type": "synced-plugin-shadowed", "related": se.PLUGIN_ID}]})
    else:
        out.append({"id": "econometrics@synced", "version": "unknown", "scope": "synced",
                    "enabled": not (plugin and where == "folder"), "installPath": str(acct / "econometrics~g2")})
    out.append({"id": "xl-fund-model@synced", "version": "unknown", "scope": "synced", "enabled": where == "user",
                "installPath": str(acct / "xl-fund-model~g2")})
    return out


# ------------------------------------------------------------------------------- 1. which generation counts
cdir = notebook(tmp / "nb")
got = se._synced_plugin_copies(cdir)
check("generations: of econometrics (no meta.json, 2.8.1) and econometrics~g2 (meta.json, 2.8.2) the one with "
      "meta.json counts, and the path is its skills/econometrics folder",
      len(got) == 1 and got[0][0] == f"{ME}_{ME_ID}" and got[0][1].parts[-3:] == ("econometrics~g2", "skills", "econometrics")
      and se.read_skill_version(got[0][1]) == "2.8.2", got)
g = tmp / "gen" / ".claude"
a = g / "plugins" / "synced" / f"{ME}_{ME_ID}"
generation(a, "econometrics", "1.0", meta=True)
generation(a, "econometrics~g2", "2.0", meta=False)
check("generations: the other side, only the OLDER folder has meta.json -> that one counts (meta.json decides, not "
      "the number)", [se.read_skill_version(p) for _, p in se._synced_plugin_copies(g)] == ["1.0"])
g = tmp / "gen2" / ".claude"
a = g / "plugins" / "synced" / f"{ME}_{ME_ID}"
generation(a, "econometrics", "1.0", meta=False)
generation(a, "econometrics~g2", "2.0", meta=False)
generation(a, "econometrics~g10", "10.0", meta=False)
check("generations: none has meta.json -> the newest by number (g10 after g2: compared as numbers, not text)",
      [se.read_skill_version(p) for _, p in se._synced_plugin_copies(g)] == ["10.0"])
for n in ("econometrics", "econometrics~g2", "econometrics~g10"):
    (a / f"{n}.meta.json").write_text("{}", encoding="utf-8")
check("generations: all three have meta.json -> the newest of them",
      [se.read_skill_version(p) for _, p in se._synced_plugin_copies(g)] == ["10.0"])
g = tmp / "gen3" / ".claude"
a = g / "plugins" / "synced" / f"{ME}_{ME_ID}"
generation(a, "econometrics-extra~g2", "3.0", meta=True)               # another skill whose name starts the same
skill(a / "econometrics~g3" / "skills" / "other")                       # the folder name without this skill inside
(a / "econometrics~gx").mkdir()
check("generations: a skill named econometrics-extra, a folder econometrics~g3 without skills/econometrics and a "
      "folder econometrics~gx are not copies of this skill", se._synced_plugin_copies(g) == [],
      se._synced_plugin_copies(g))
check("generations: no plugins/synced folder -> no copies, no error", se._synced_plugin_copies(tmp / "nothing") == [])

# ------------------------------------------------------------------------------- 2. signed_in_synced
sides = tmp / "sides"
only_old = sides / "old" / ".claude"
skill(only_old / "skills" / "synced" / f"{ME}_{ME_ID}" / "docx")
only_new = sides / "new" / ".claude"
skill(only_new / "plugins" / "synced" / f"{ME}_{ME_ID}" / "a" / "skills" / "a")
only_other = sides / "other" / ".claude"
skill(only_other / "skills" / "synced" / f"{OTHER}_{OTHER_ID}" / "docx")
skill(only_other / "plugins" / "synced" / f"{OTHER}_{OTHER_ID}" / "a" / "skills" / "a")
a_file = sides / "file" / ".claude"
(a_file / "skills" / "synced").mkdir(parents=True)
(a_file / "skills" / "synced" / f"{ME}_{ME_ID}").write_text("x", encoding="utf-8")
check("signed_in_synced: the signed-in account's folder in skills/synced only -> True", se.signed_in_synced(only_old, ME))
check("signed_in_synced: in plugins/synced only -> True", se.signed_in_synced(only_new, ME))
check("signed_in_synced: only another account's folders, in both places -> False",
      se.signed_in_synced(only_other, ME) is False)
check("signed_in_synced: the account unknown -> False", se.signed_in_synced(only_old, None) is False)
check("signed_in_synced: a FILE with the account's name is not its folder -> False",
      se.signed_in_synced(a_file, ME) is False)
check("signed_in_synced: no .claude at all -> False, no error", se.signed_in_synced(tmp / "nothing", ME) is False)

# ------------------------------------------------------------------------------- 3. copies and listing
cp = se.skill_copies(cdir, org_id=ME)
app = [c for c in cp if c["kind"] == se.APP_COPY]
mine = [c for c in app if c.get("format") == se.PLUGIN_FORMAT]
check("skill_copies (notebook shape): the signed-in account's copy synced as a plugin is listed, 2.8.2, 'signed in'",
      len(mine) == 1 and mine[0]["version"] == "2.8.2" and mine[0]["account"] == "signed in", app)
check("skill_copies: the old generation (2.8.1) is not listed", not any(c["version"] == "2.8.1" for c in cp), cp)
check("skill_copies: the other account's copy in the old layout is 'other' (the signed-in account has synced "
      "folders, though no copy of this skill in skills/synced)",
      [c["account"] for c in app if "format" not in c] == ["other"] and len(app) == 2, app)
check("skill_copies: without the account every synced copy is 'unknown', in both layouts",
      [c["account"] for c in se.skill_copies(cdir) if c["kind"] == se.APP_COPY] == ["unknown", "unknown"])
check("skill_copies: signed in to the OTHER account -> its old-layout copy is 'signed in' and the plugin-layout copy "
      "'other'", {c.get("format", "old"): c["account"] for c in se.skill_copies(cdir, org_id=OTHER)
                  if c["kind"] == se.APP_COPY} == {"old": "signed in", se.PLUGIN_FORMAT: "other"})
folder = tmp / "work"
folder.mkdir()
lst = se.skill_listing(cdir, run=runner(plugins=listing(cdir)), which=CLAUDE, cwd=folder, org_id=ME)
# the plugin's 2 SKILL.md + the other uploaded skill's 1 + the 3 built-in ones; not the other account's 5
check("listing (notebook shape): 6 skills = plugin 2 + another synced plugin 1 + 3 built-in; the other account's 5 "
      "and the shadowed copy are not counted", lst["checked"] and lst["skills"] == 6, lst.get("skills"))
check("listing: the shadowed econometrics@synced is not an enabled plugin (2: the plugin and the other synced one)",
      lst["enabled_plugins"] == 2 and lst["others_enabled"] == ["xl-fund-model@synced"], lst)
check("listing: app_copy_not_loaded says 'shadowed'", lst.get("app_copy_not_loaded") == "shadowed", lst)
lst_unknown = se.skill_listing(cdir, run=runner(plugins=listing(cdir)), which=CLAUDE, cwd=folder, org_id=None)
check("listing: the other side, account unknown -> the other account's 5 skills are counted (11)",
      lst_unknown["skills"] == 11, lst_unknown.get("skills"))
for label, notes in (("a string", "synced-plugin-shadowed"), ("None", None), ("a list of strings", ["synced-plugin-shadowed"]),
                     ("another type", [{"type": "something-else"}])):
    check(f"_is_shadowed: noteDetails = {label} -> False, no error", se._is_shadowed({"noteDetails": notes}) is False)
check("_is_shadowed: an entry that is not a dict -> False", se._is_shadowed(None) is False)

# ------------------------------------------------------------------------------- 4. doctor end to end
rep = se.doctor(offline=True, cdir=cdir, env={}, run=runner(plugins=listing(cdir)), which=CLAUDE, os_name="posix",
                cwd=str(folder))
mine = next(c for c in rep["copies"] if c.get("format") == se.PLUGIN_FORMAT)
check("doctor: the signed-in account's copy carries loaded False and not_loaded 'shadowed'; the report is JSON",
      mine.get("loaded") is False and mine.get("not_loaded") == "shadowed" and json.loads(json.dumps(rep)), mine)
check("doctor: no other copy carries 'loaded'", [c for c in rep["copies"] if "loaded" in c] == [mine])
rep["latest"] = {"version": "2.11.2", "status": "ok"}
rep["actions"] = se.doctor_actions(rep)
item = [a for a in rep["actions"] if "Claude app copy" in a]
check("To do: one item about the Claude app copy, with the signed-in account's version (2.8.2), not the other "
      "account's (2.11.0)", len(item) == 1 and "is 2.8.2, the latest is 2.11.2" in item[0] and "2.11.0" not in item[0],
      rep["actions"])
check("To do: the item says Claude Code does not load the copy here, why (shadowed), what it is for and how to "
      "update it; not that it 'reaches Claude Code'",
      item and "does not load that copy here" in item[0] and se.NOT_LOADED["shadowed"] in item[0]
      and "conversations in the Claude app" in item[0] and "Customize -> Skills, upload" in item[0]
      and "reaches Claude Code" not in item[0], item)
check("To do: the listing of this folder is not crowded (6 skills), so no clean-folder item",
      not any("crowded" in a for a in rep["actions"]), rep["actions"])
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    se.print_doctor(rep)
lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("  copy: " + se.APP_COPY)]
check("printed: the signed-in copy line says it is not loaded here and who uses it; the other account's line "
      "does not", len(lines) == 2
      and any("2.8.2, the signed-in account's copy, not loaded by Claude Code here" in ln
              and "used by conversations in the Claude app" in ln for ln in lines)
      and any("2.11.0, another Claude account's copy" in ln and "not loaded" not in ln for ln in lines), lines)
rep_u = se.doctor(offline=True, cdir=cdir, env={}, run=runner(auth="", plugins=listing(cdir)), which=CLAUDE,
                  os_name="posix", cwd=str(folder))
check("doctor, account not read: both synced copies 'unknown'; only the plugin-layout one is marked not loaded "
      "(the entry of `claude plugin list` is that layout's)",
      {c.get("format", "old"): (c["account"], c.get("loaded")) for c in rep_u["copies"] if c["kind"] == se.APP_COPY}
      == {"old": ("unknown", None), se.PLUGIN_FORMAT: ("unknown", False)}, rep_u["copies"])
rep_o = se.doctor(offline=True, cdir=cdir, env={}, run=runner(auth={**AUTH, "orgId": OTHER}, plugins=listing(cdir)),
                  which=CLAUDE, os_name="posix", cwd=str(folder))
check("doctor, signed in to the OTHER account: the plugin-layout copy is another account's and is not marked 'not "
      "loaded' (the shadowed entry is the signed-in account's)",
      [("loaded" in c, c["account"]) for c in rep_o["copies"] if c.get("format") == se.PLUGIN_FORMAT] == [(False, "other")],
      rep_o["copies"])
new_only = tmp / "newonly" / ".claude"
generation(new_only / "plugins" / "synced" / f"{ME}_{ME_ID}", "econometrics", "2.8.2", meta=True)
rep_n = se.doctor(offline=True, cdir=new_only, env={}, run=runner(), which=CLAUDE, os_name="posix", cwd=str(folder))
check("doctor: with plugins/synced and no skills/synced folder the account is still read (claude auth status)",
      rep_n["account"]["org_id"] == ME and [c.get("account") for c in rep_n["copies"]] == ["signed in"], rep_n["copies"])

# ------------------------------------------------------------------------------- 5. a prepared folder
prep = tmp / "prepared"
(prep / ".claude").mkdir(parents=True)
settings, off = ws.workspace_settings(listing(cdir))          # the file is what workspace.py itself writes
(prep / ".claude" / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
rep_p = se.doctor(offline=True, cdir=cdir, env={}, run=runner(plugins=listing(cdir, where="folder")), which=CLAUDE,
                  os_name="posix", cwd=str(prep))
lp = rep_p["listing"]
check("prepared folder: prepared, the skill not off, 5 skills (plugin 2 + 3 built-in), not crowded",
      lp["prepared"] and not lp["skill_off"] and lp["skills"] == 5 and lp["crowded"] is False, lp)
rep_p["latest"] = {"version": "2.11.2", "status": "ok"}
rep_p["actions"] = se.doctor_actions(rep_p)
item = [a for a in rep_p["actions"] if "Claude app copy" in a]
check("prepared folder: the copy turned off there is 'not loaded' because it is off, and the item says so (not "
      "'shadowed', not 'reaches Claude Code')",
      lp.get("app_copy_not_loaded") == "off" and len(item) == 1 and se.NOT_LOADED["off"] in item[0]
      and "shadowed" not in item[0] and "reaches Claude Code" not in item[0], (lp, item))
check("prepared folder: no item offers a clean folder or calls the listing crowded",
      not any("crowded" in a or "clean analysis folder" in a for a in rep_p["actions"]), rep_p["actions"])
many = tmp / "many" / ".claude"
shutil.copytree(cdir, many)
for k in range(se.CROWDED_SKILLS):
    skill(many / "skills" / "synced" / f"{OTHER}_{OTHER_ID}" / f"more{k}")
lm = se.skill_listing(many, run=runner(plugins=listing(many, where="folder")), which=CLAUDE, cwd=prep, org_id=ME)
check(f"prepared folder: {se.CROWDED_SKILLS} more skills in the OTHER account's folder still give 5 and not crowded "
      "(the v2.11.2 doctor counted them: 110 skills in a prepared folder on the notebook)",
      lm["skills"] == 5 and lm["crowded"] is False, lm.get("skills"))

# ------------------------------------------------------------------------------- 6. only the synced copy
solo = notebook(tmp / "solo", plugin=False)
rep_s = se.doctor(offline=True, cdir=solo, env={}, run=runner(plugins=listing(solo, plugin=False)), which=CLAUDE,
                  os_name="posix", cwd=str(folder))
mine = next(c for c in rep_s["copies"] if c.get("format") == se.PLUGIN_FORMAT)
check("no plugin, the synced copy enabled and not shadowed: no 'loaded' key and no app_copy_not_loaded",
      "loaded" not in mine and "app_copy_not_loaded" not in rep_s["listing"], (mine, rep_s["listing"]))
rep_s["latest"] = {"version": "2.11.2", "status": "ok"}
item = [a for a in se.doctor_actions(rep_s) if "Claude app copy" in a]
check("no plugin: the item is the plain update order (it reaches Claude Code at its next start)",
      len(item) == 1 and "is 2.8.2, the latest is 2.11.2: in the Claude app" in item[0]
      and "reaches Claude Code at its next start" in item[0] and "does not load" not in item[0], item)
pl = listing(solo, plugin=False)
pl[-1]["enabled"] = False                                 # another synced plugin turned off; this skill's is on
check("no plugin: ANOTHER synced plugin that is off says nothing about this skill's copy (no app_copy_not_loaded)",
      "app_copy_not_loaded" not in se.skill_listing(solo, run=runner(plugins=pl), which=CLAUDE, cwd=folder, org_id=ME))
check("no plugin: the synced copy's own skill is counted (1 + the other synced plugin 1 + 3 built-in = 5)",
      rep_s["listing"]["skills"] == 5 and rep_s["listing"]["enabled_plugins"] == 2, rep_s["listing"])

# ------------------------------------------------------------------------------- 7. workspace_settings
ep = settings["enabledPlugins"]
check("workspace: next to the marketplace plugin the synced copy is turned off; the plugin is kept on; other "
      "plugins off", ep == {se.PLUGIN_ID: True, "econometrics@synced": False, "xl-fund-model@synced": False}
      and set(off) == {"econometrics@synced", "xl-fund-model@synced"}, (ep, off))
again, off2 = ws.workspace_settings(listing(cdir, where="folder"), existing=settings)
check("workspace: a second run, with the listing Claude Code gives inside that folder (the copy disabled, no note), "
      "writes the same settings and turns nothing else off", again == settings and off2 == [], (again, off2))
solo_set, solo_off = ws.workspace_settings(listing(solo, plugin=False))
check("workspace: with no marketplace plugin the synced copy is the skill and is kept on",
      solo_set["enabledPlugins"]["econometrics@synced"] is True and "econometrics@synced" not in solo_off, solo_set)
back, _ = ws.workspace_settings(listing(solo, plugin=False), existing=settings)
check("workspace: after the plugin is uninstalled, a new run turns the synced copy back on in a folder that had it off",
      back["enabledPlugins"]["econometrics@synced"] is True, back["enabledPlugins"])
by_scope, _ = ws.workspace_settings([{"id": se.PLUGIN_ID, "enabled": True, "scope": "user"},
                                     {"id": "econometrics@uploads", "enabled": True, "scope": "synced"}])
by_id, _ = ws.workspace_settings([{"id": se.PLUGIN_ID, "enabled": True, "scope": "user"},
                                  {"id": "econometrics@synced", "enabled": True}])
two_local, _ = ws.workspace_settings([{"id": se.PLUGIN_ID, "enabled": True, "scope": "user"},
                                      {"id": "econometrics@fork", "enabled": True, "scope": "user"}])
check("workspace: a synced copy is known by scope 'synced' or by the id ending in @synced; two marketplace plugins "
      "of the name are both kept (neither is a synced copy)",
      by_scope["enabledPlugins"]["econometrics@uploads"] is False and by_id["enabledPlugins"]["econometrics@synced"] is False
      and two_local["enabledPlugins"] == {se.PLUGIN_ID: True, "econometrics@fork": True},
      (by_scope, by_id, two_local))
kept, _ = ws.workspace_settings([{"id": se.PLUGIN_ID, "enabled": True, "scope": "user"},
                                 {"id": "other@synced", "enabled": True, "scope": "synced"},
                                 {"id": "other@m", "enabled": True, "scope": "user"},
                                 {"id": "solo@synced", "enabled": True, "scope": "synced"}],
                                keep=ws.KEEP + ("other", "solo"))
check("workspace --keep: the same rule for another kept name (other@synced off next to other@m; solo@synced, alone, on)",
      kept["enabledPlugins"] == {se.PLUGIN_ID: True, "other@m": True, "other@synced": False, "solo@synced": True},
      kept["enabledPlugins"])
by_full_id, _ = ws.workspace_settings([{"id": "other@synced", "enabled": True, "scope": "synced"},
                                       {"id": "other@m", "enabled": True, "scope": "user"}],
                                      keep=("other@synced",))
check("workspace --keep other@synced (the full id): the marketplace plugin of that name is not kept, so the synced "
      "copy the user asked for stays on and other@m goes off",
      by_full_id["enabledPlugins"] == {"other@m": False, "other@synced": True}, by_full_id["enabledPlugins"])

# ------------------------------------------------------------------------------- 8. folder_settings
def fs(enabled):
    d = Path(tempfile.mkdtemp(dir=tmp))
    (d / ".claude").mkdir()
    (d / ".claude" / "settings.json").write_text(json.dumps(
        {"enabledPlugins": enabled, ws.PREPARED_KEY: "econometrics/workspace.py"}), encoding="utf-8")
    return se.folder_settings(d)


check("folder_settings: the synced copy off and the plugin on -> the skill is not off, the folder is prepared",
      fs({se.PLUGIN_ID: True, "econometrics@synced": False, "a@m": False}) ==
      {"prepared": True, "plugins_off": 2, "plugins_on": 1, "skill_off": False})
check("folder_settings: both off -> the skill is off, not prepared",
      fs({se.PLUGIN_ID: False, "econometrics@synced": False})["skill_off"] is True
      and fs({se.PLUGIN_ID: False, "econometrics@synced": False})["prepared"] is False)
check("folder_settings: the plugin off and no other entry -> the skill is off (as before v2.11.3)",
      fs({se.PLUGIN_ID: False, "a@m": True})["skill_off"] is True)
check("folder_settings: the plugin off and the synced copy on -> the skill is not off (the copy is the skill there)",
      fs({se.PLUGIN_ID: False, "econometrics@synced": True})["skill_off"] is False)


# ------------------------------------------------------------------------------- 9. review r1-B
# S2-2: a folder that cannot be read. Path.iterdir raises for the paths under `deny`, as with no permission.
real_iterdir = Path.iterdir


def deny_under(*roots):
    roots = [str(r) for r in roots]

    def iterdir(self):
        if any(str(self) == r or str(self).startswith(r + "/") or str(self).startswith(r + "\\") for r in roots):
            raise PermissionError(13, "Permission denied", str(self))
        return real_iterdir(self)
    return iterdir


two = tmp / "two" / ".claude"
shutil.copytree(cdir, two)
generation(two / "plugins" / "synced" / f"{OTHER}_{OTHER_ID}", "econometrics~g4", "2.9.0", meta=True)
full = se.skill_copies(two, org_id=ME)
for what, root in (("the signed-in account's folder in plugins/synced", two / "plugins" / "synced" / f"{ME}_{ME_ID}"),
                   ("plugins/synced itself", two / "plugins" / "synced")):
    Path.iterdir = deny_under(root)
    try:
        got = se.skill_copies(two, org_id=ME)
        err = None
    except Exception as e:  # noqa: BLE001
        got, err = [], e
    finally:
        Path.iterdir = real_iterdir
    kinds = [(c["kind"], c["version"]) for c in got]
    check(f"no permission to read {what}: no error, the plugin (2.11.2) and the old-layout copy (2.11.0) are still "
          "listed, and only the copies under the unreadable folder are missing (the error emptied the whole list)",
          err is None and ("plugin", "2.11.2") in kinds and any(v == "2.11.0" for _, v in kinds)
          and not any(v == "2.8.2" for _, v in kinds) and len(got) < len(full), (err, kinds))
Path.iterdir = deny_under(two / "plugins" / "synced", two / "skills" / "synced")
try:
    check("signed_in_synced with both synced folders unreadable: False, no error", se.signed_in_synced(two, ME) is False)
finally:
    Path.iterdir = real_iterdir
real_copies = se.skill_copies
se.skill_copies = lambda *a, **k: (_ for _ in ()).throw(OSError("disk"))
try:
    rep_e = se.doctor(offline=True, cdir=cdir, env={}, run=runner(plugins=listing(cdir)), which=CLAUDE,
                      os_name="posix", cwd=str(folder))
finally:
    se.skill_copies = real_copies
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    se.print_doctor(rep_e)
check("doctor when the copies cannot be listed at all: an empty list WITH a 'copies_error' note, and the printed "
      "report says the copies were not checked (the list default carried no note)",
      rep_e["copies"] == [] and "not checked" in rep_e.get("copies_error", "")
      and "copies of the skill: not checked" in buf.getvalue(), (rep_e.get("copies_error"), buf.getvalue()[-400:]))
check("  ... and a doctor that could list them has no such note", "copies_error" not in rep)

# S2-3: settings.local.json overrides settings.json for the same plugin
def fs2(project, local):
    d = Path(tempfile.mkdtemp(dir=tmp))
    (d / ".claude").mkdir()
    (d / ".claude" / "settings.json").write_text(json.dumps(
        {"enabledPlugins": project, ws.PREPARED_KEY: "econometrics/workspace.py"}), encoding="utf-8")
    (d / ".claude" / "settings.local.json").write_text(json.dumps({"enabledPlugins": local}), encoding="utf-8")
    return se.folder_settings(d)


check("folder_settings: the plugin on in settings.json and off in settings.local.json -> off (the local file wins): "
      "the skill is off and the folder is not prepared; 1 plugin off, 0 on",
      fs2({se.PLUGIN_ID: True}, {se.PLUGIN_ID: False}) ==
      {"prepared": False, "plugins_off": 1, "plugins_on": 0, "skill_off": True})
check("folder_settings: the other way, off in settings.json and on in settings.local.json -> on",
      fs2({se.PLUGIN_ID: False, "a@m": False}, {se.PLUGIN_ID: True}) ==
      {"prepared": True, "plugins_off": 1, "plugins_on": 1, "skill_off": False})

# S2-4: prepared with the plugin, and the plugin uninstalled later
gone = [{"id": "econometrics@synced", "version": "unknown", "scope": "synced", "enabled": False,
         "installPath": str(cdir / "plugins" / "synced" / f"{ME}_{ME_ID}" / "econometrics~g2")}]
rep_g = se.doctor(offline=True, cdir=cdir, env={}, run=runner(plugins=gone), which=CLAUDE, os_name="posix", cwd=str(prep))
rep_g["latest"] = {"version": "2.11.2", "status": "ok"}
acts_g = se.doctor_actions(rep_g)
item = [a for a in acts_g if "the skill is not on in this folder" in a]
check("a prepared folder whose plugin was uninstalled later (only the synced copy listed, off): one item says the "
      "skill is not on in this folder and gives the workspace.py command with the folder",
      rep_g["listing"]["prepared"] and rep_g["listing"]["skill_plugin_on"] is False and len(item) == 1
      and "workspace.py" in item[0] and str(prep) in item[0], (rep_g["listing"], acts_g))
check("  ... and the prepared folder with the plugin still installed has no such item (skill_plugin_on True)",
      lp["skill_plugin_on"] is True and not any("the skill is not on in this folder" in a for a in rep_p["actions"]))

only_copy = se.skill_listing(cdir, run=runner(plugins=listing(cdir, plugin=False)), which=CLAUDE, cwd=folder, org_id=ME)
check("skill_plugin_on is about a plugin of a marketplace: with only the synced copy enabled it is False",
      only_copy["checked"] and only_copy["skill_plugin_on"] is False and "app_copy_not_loaded" not in only_copy, only_copy)

# S3-3 and the type guards: entries of another shape
noflag = [{"id": se.PLUGIN_ID, "version": "2.11.2", "scope": "user", "enabled": True, "installPath": ""},
          {"id": "econometrics@synced", "scope": "synced", "installPath": ""}]
ln = se.skill_listing(cdir, run=runner(plugins=noflag), which=CLAUDE, cwd=folder, org_id=ME)
check("an econometrics@synced entry without the 'enabled' field is not called turned off (no app_copy_not_loaded)",
      ln["checked"] and "app_copy_not_loaded" not in ln, ln)
odd = ["econometrics@synced", None, 7,
       {"id": "econometrics@synced", "enabled": True, "noteDetails": {"type": "synced-plugin-shadowed"}},
       {"id": "x@synced", "enabled": True, "noteDetails": "synced-plugin-shadowed"},
       {"id": "y@synced", "enabled": True, "noteDetails": [None, 3, {"type": "synced-plugin-shadowed"}]}]
lo = se.skill_listing(cdir, run=runner(plugins=odd), which=CLAUDE, cwd=folder, org_id=ME)
check("a plugin list with entries that are not objects and noteDetails that is not a list: no error; only the entry "
      "whose noteDetails is a LIST with the shadowed note is left out (2 enabled plugins of the 3 objects)",
      lo["checked"] and lo["enabled_plugins"] == 2 and "app_copy_not_loaded" not in lo, lo)
check("_is_shadowed: noteDetails as a dict or a string -> False; a list with the note among other things -> True",
      se._is_shadowed(odd[3]) is False and se._is_shadowed(odd[4]) is False and se._is_shadowed(odd[5]) is True)
arabic = tmp / "arabic" / ".claude" / "plugins" / "synced" / f"{ME}_{ME_ID}"
generation(arabic, "econometrics~g\u0663", "2.8.3", meta=True)
generation(arabic, "econometrics~g2", "2.8.2", meta=False)
check("generations: a folder whose number is not ASCII digits (econometrics~g + ARABIC-INDIC THREE) is not a "
      "generation; the ~g2 one counts",
      [p_.parent.parent.name for _, p_ in se._synced_plugin_copies(tmp / "arabic" / ".claude")] == ["econometrics~g2"])

# workspace: the marketplace plugin installed and turned off at the user level, next to the synced copy
off_user, _ = ws.workspace_settings([{"id": se.PLUGIN_ID, "enabled": False, "scope": "user"},
                                     {"id": "econometrics@synced", "enabled": True, "scope": "synced"}])
check("workspace: the marketplace plugin installed but off in the user settings still counts as installed: the "
      "folder turns it on and turns the synced copy off (one copy of the skill, the plugin's)",
      off_user["enabledPlugins"] == {se.PLUGIN_ID: True, "econometrics@synced": False}, off_user)

# S3-4: the account not read and two copies synced as plugins
rep_a = se.doctor(offline=True, cdir=two, env={}, run=runner(auth="not json", plugins=listing(two)), which=CLAUDE,
                  os_name="posix", cwd=str(folder))
rep_a["latest"] = {"version": "2.11.2", "status": "ok"}
amb = [a for a in se.doctor_actions(rep_a) if "could not be read" in a]
check("account not read, a copy in each layout: the item names both folders (skills/synced or plugins/synced) and "
      "keeps 'Claude Code lists the copy of the account it is signed in to' (one of them may be loaded)",
      len(amb) == 1 and "skills/synced or plugins/synced" in amb[0] and "Claude Code lists the copy" in amb[0]
      and "does not load these copies" not in amb[0], amb)
only = tmp / "only" / ".claude"
shutil.copytree(two, only)
shutil.rmtree(only / "skills" / "synced" / f"{OTHER}_{OTHER_ID}")
rep_o = se.doctor(offline=True, cdir=only, env={}, run=runner(auth="not json", plugins=listing(only)), which=CLAUDE,
                  os_name="posix", cwd=str(folder))
rep_o["latest"] = {"version": "2.11.2", "status": "ok"}
amb = [a for a in se.doctor_actions(rep_o) if "could not be read" in a]
check("account not read, both copies synced as plugins (2.8.2 and 2.9.0) and not loaded here: the item says Claude "
      "Code does not load these copies, not that it lists one of them",
      len(amb) == 1 and "does not load these copies" in amb[0] and "Claude Code lists the copy" not in amb[0]
      and "2.8.2" in amb[0] and "2.9.0" in amb[0], (amb, [(c["kind"], c.get("account"), c.get("loaded")) for c in rep_o["copies"]]))

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
