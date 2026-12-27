"""tools/data_files.py (v2.12.31): the files the tests and worked example 06 download, with no network here: `download`
gets an opener and a clock written in this file.

  1. the list: each file pinned to a commit of 40 hex digits, with a SHA-256;
  2. download: an error that may pass is tried again, with the waits in order; another one is not; a file with another
     SHA-256 is refused; the waits are long on GitHub Actions and one, short, elsewhere;
  3. fetch and read: downloaded once, a damaged copy replaced, a cache that cannot be written, no partial file left;
  4. the command line and the workflow: the CI jobs that need the data get it before the suites, from the cache;
  5. nothing else in tests/ and examples/ downloads by itself.

Run from the repository root:  python3 tests/test_data_files.py
"""
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
from http.client import IncompleteRead
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
import _console  # noqa: E402,F401  (strings with characters cp1252 cannot encode; test_windows_console)
import data_files as df  # noqa: E402

ok = []


def check(name, cond, info=""):
    if callable(cond):
        try:
            cond = cond()
        except (Exception, SystemExit) as e:  # noqa: BLE001
            cond, info = False, f"{type(e).__name__}: {e}"
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def attempt(fn, default=None):
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            return fn()
    except (Exception, SystemExit) as e:  # noqa: BLE001
        return default if default is not None else e


BLOB = b"a,b\n1,2\n"


def http(code):
    return urllib.error.HTTPError("http://x/f", code, "Backend.max_conn reached" if code == 503 else "no", None, None)


class Server:
    """An opener that gives the answers of a list in order (bytes, or an exception to raise); the last one repeats."""

    def __init__(self, *answers):
        self.answers, self.calls, self.slept = list(answers), [], []

    def __call__(self, url, timeout=None):
        self.calls.append((url, timeout))
        a = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(a, Exception):
            raise a
        return contextlib.closing(io.BytesIO(a))

    def get(self, waits, sha):
        return attempt(lambda: df.download("http://x/f", sha, waits=waits, opener=self, sleep=self.slept.append))


SHA = hashlib.sha256(BLOB).hexdigest()

# ----------------------------------------------------------------------------------- 1. the list
check("five files, each from a URL pinned to a commit (40 hex digits, no branch name) and with a SHA-256",
      len(df.FILES) == 5 and all(re.fullmatch(r"https://raw\.githubusercontent\.com/[\w-]+/[\w-]+/[0-9a-f]{40}/\S+", f["url"])
                                 and re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) for f in df.FILES.values()), df.FILES)

# ----------------------------------------------------------------------------------- 2. download
s1 = Server(http(503), http(503), http(503), BLOB)
r1 = s1.get((5, 15, 45, 90), SHA)
check("three answers 503 and then the file: the bytes, after four requests and the first three waits, in order",
      r1 == BLOB and len(s1.calls) == 4 and s1.slept == [5, 15, 45] and s1.calls[0] == ("http://x/f", 60), (r1, s1.slept))
s2 = Server(http(503))
r2 = s2.get((5, 15), SHA)
check("503 every time: DataUnavailable after one request more than there are waits, with the URL and the error in it",
      isinstance(r2, df.DataUnavailable) and len(s2.calls) == 3 and s2.slept == [5, 15] and "503" in str(r2)
      and "http://x/f" in str(r2), (r2, s2.slept))
passing = {c: Server(http(c), BLOB) for c in (408, 429, 500, 502, 504, 599)}
passing.update({"no connection": Server(urllib.error.URLError("refused"), BLOB), "timeout": Server(TimeoutError("t"), BLOB)})
got = {k: s.get((1,), SHA) for k, s in passing.items()}
check("tried again: 408, 429, each 5xx, no connection, a timeout (8 of 8 give the file at the second request)",
      sum(v == BLOB for v in got.values()) == 8 and all(len(s.calls) == 2 for s in passing.values()), got)
final = {c: Server(http(c), BLOB) for c in (400, 401, 403, 404, 410, 499)}
got = {c: s.get((1, 1), SHA) for c, s in final.items()}
check("not tried again: 400, 401, 403, 404, 410, 499 (6 of 6 DataUnavailable after one request and no wait)",
      sum(isinstance(v, df.DataUnavailable) for v in got.values()) == 6
      and all(len(s.calls) == 1 and s.slept == [] for s in final.values()), got)
s3 = Server(b"another file")
r3 = s3.get((1, 1), SHA)
check("a file with another SHA-256 is refused, with its hash in the message, and is not asked for again",
      isinstance(r3, df.DataUnavailable) and hashlib.sha256(b"another file").hexdigest() in str(r3) and len(s3.calls) == 1, r3)
saved = {k: os.environ.get(k) for k in ("GITHUB_ACTIONS", "ECONOMETRICS_TEST_DATA")}
slept = {}
for label, value in (("ci", "true"), ("ci, capital", "True"), ("elsewhere", None), ("false", "false")):
    os.environ.pop("GITHUB_ACTIONS", None)
    if value:
        os.environ["GITHUB_ACTIONS"] = value
    s4 = Server(http(503))
    s4.get(None, SHA)
    slept[label] = s4.slept
check("the waits by default: five that grow, 335 s in all, on GitHub Actions; one of 5 s elsewhere (a computer with no "
      "network must not wait minutes for a SKIP)",
      slept == {"ci": [5, 15, 45, 90, 180], "ci, capital": [5, 15, 45, 90, 180], "elsewhere": [5], "false": [5]}
      and sum(slept["ci"]) == 335, slept)
os.environ.pop("GITHUB_ACTIONS", None)

# ----------------------------------------------------------------------------------- 3. fetch and read
tmp = Path(tempfile.mkdtemp())
real_files = df.FILES
df.FILES = {"f.csv": {"url": "http://x/f", "sha256": SHA}}
os.environ["ECONOMETRICS_TEST_DATA"] = str(tmp / "new" / "cache")
s5 = Server(BLOB)
kw = {"opener": s5, "sleep": s5.slept.append}
p1, p2 = attempt(lambda: df.fetch("f.csv", **kw)), attempt(lambda: df.fetch("f.csv", **kw))
check("fetch: downloaded once into the folder of ECONOMETRICS_TEST_DATA (created), named by the hash and the name; the "
      "second call reads the disk; no partial file is left; read gives the bytes",
      lambda: p1 == p2 == tmp / "new" / "cache" / f"{SHA[:16]}-f.csv" and p1.read_bytes() == BLOB and len(s5.calls) == 1
      and [x.name for x in p1.parent.iterdir()] == [p1.name] and df.read("f.csv", **kw) == BLOB, (p1, p2, len(s5.calls)))
attempt(lambda: p1.write_bytes(b"damaged"))
p3 = attempt(lambda: df.fetch("f.csv", **kw))
check("  ... a damaged copy on the disk is downloaded again", lambda: p3 == p1 and p1.read_bytes() == BLOB and len(s5.calls) == 2,
      (p3, len(s5.calls)))
attempt(lambda: p1.write_bytes(b"damaged"))
s_bad = Server(http(404))
r_bad = attempt(lambda: df.fetch("f.csv", opener=s_bad, sleep=s_bad.slept.append))
check("  ... and when it cannot be had again the damaged copy is not used: DataUnavailable",
      isinstance(r_bad, df.DataUnavailable), r_bad)


def refusing(method):
    """fetch and read with Path.<method> refused, as in a folder that cannot be written."""
    real = getattr(Path, method)

    def refuse(self, *a, **k):
        raise PermissionError("read only")
    setattr(Path, method, refuse)
    try:
        return attempt(lambda: df.fetch("f.csv", **kw)), attempt(lambda: df.read("f.csv", **kw))
    finally:
        setattr(Path, method, real)


shutil.rmtree(tmp / "new", ignore_errors=True)
no_write = refusing("write_bytes")
no_replace = refusing("replace")
attempt(lambda: (tmp / "new" / "cache").mkdir(parents=True, exist_ok=True))
attempt(lambda: (tmp / "new" / "cache" / f"{SHA[:16]}-f.csv").write_bytes(b"damaged"))
no_unlink = refusing("unlink")
left = [x.name for x in (tmp / "new" / "cache").iterdir()]
shutil.rmtree(tmp / "new", ignore_errors=True)
no_final = refusing("replace")
left_final = [x.name for x in (tmp / "new" / "cache").iterdir()]
attempt(lambda: (tmp / "new" / "cache" / f"{SHA[:16]}-f.csv").write_bytes(BLOB))
no_read = refusing("read_bytes")
attempt(lambda: (tmp / "new" / "cache" / f"{SHA[:16]}-f.csv").unlink())
attempt(lambda: (tmp / "new" / "cache" / f"{SHA[:16]}-f.csv").mkdir())
a_folder = attempt(lambda: df.fetch("f.csv", **kw))
attempt(lambda: (tmp / "new" / "cache" / f"{SHA[:16]}-f.csv").rmdir())
def refused_stat(self, *a, **k):
    raise PermissionError("another user's folder")


real_exists = Path.exists
Path.exists = refused_stat
no_look = attempt(lambda: df.fetch("f.csv", **kw))
Path.exists = real_exists
attempt(lambda: (tmp / "a file").write_bytes(b""))
os.environ["ECONOMETRICS_TEST_DATA"] = str(tmp / "a file")
no_folder = attempt(lambda: df.fetch("f.csv", **kw))
os.environ["ECONOMETRICS_TEST_DATA"] = ""
here = os.getcwd()
os.chdir(tmp)
by_default = attempt(lambda: df.fetch("f.csv", **kw))
os.chdir(here)
check("  ... a copy that cannot be read, a folder in its place, or a cache folder that cannot be looked into: the checked bytes in memory; a cache folder that cannot be "
      "made: another, temporary one; the variable set to nothing: the default folder, not the current one; a final name that "
      "is refused leaves no partial file",
      lambda: all(isinstance(f, io.BytesIO) and f.getvalue() == BLOB for f in (no_read[0], a_folder, no_look)) and no_folder.read_bytes() == BLOB
      and (tmp / "a file") not in no_folder.parents and by_default.parent == Path(tempfile.gettempdir()) / "econometrics-test-data"
      and left_final == [] and isinstance(no_final[0], io.BytesIO), (no_read, a_folder, no_folder, by_default, left, left_final))
attempt(lambda: by_default.unlink())
attempt(lambda: shutil.rmtree(no_folder.parent))
os.environ["ECONOMETRICS_TEST_DATA"] = str(tmp / "new" / "cache")
names = []
real_write = Path.write_bytes
Path.write_bytes = lambda self, b_: (names.append(self.name), real_write(self, b_))[1]
attempt(lambda: df.fetch("f.csv", **kw))
Path.write_bytes = real_write
broken_reply = Server(IncompleteRead(b"a"), IncompleteRead(b"a"), BLOB)
notes = io.StringIO()
with contextlib.redirect_stderr(notes):
    try:
        r_broken = df.download("http://x/f", SHA, waits=(7, 2), opener=broken_reply, sleep=broken_reply.slept.append)
    except Exception as e:  # noqa: BLE001
        r_broken = e
check("  ... the partial file has the number of the process in its name (two test files may download at once); an answer cut "
      "in the middle is tried again, with the waits in the order given (7, 2), each announced on stderr with its seconds",
      names == [f"{SHA[:16]}-f.part{os.getpid()}"] and r_broken == BLOB and broken_reply.slept == [7, 2]
      and "trying again in 7 s" in notes.getvalue() and "trying again in 2 s" in notes.getvalue(), (names, r_broken, notes.getvalue()))
check("a cache folder that cannot be written (the file or its final name), or a damaged copy that cannot be deleted: the "
      "checked bytes in memory, from fetch and from read (3 of 3)",
      lambda: all(isinstance(f, io.BytesIO) and f.getvalue() == BLOB and r == BLOB for f, r in (no_write, no_replace, no_unlink)),
      (no_write, no_replace, no_unlink))

# ----------------------------------------------------------------------------------- 4. command line, workflow
real_fetch, asked = df.fetch, []


def fake_fetch(name, bad=(), **k):
    asked.append(name)
    if name in bad:
        raise df.DataUnavailable("503")
    return tmp / name


df.FILES = {"a": {}, "b": {}, "c": {}}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    df.fetch = fake_fetch
    rc_ok = attempt(df.main, -1)
    n_ok = len(asked)
    df.fetch = lambda name: fake_fetch(name, bad=("b",))
    rc_bad = attempt(df.main, -1)
df.fetch, df.FILES = real_fetch, real_files
check("the command line: exit code 0 with every file; with one that cannot be had it stops there with exit code 1 and "
      "names it (the next file of a host that is down is not waited for)",
      rc_ok == 0 and n_ok == 3 and rc_bad == 1 and asked[3:] == ["a", "b"] and "UNAVAILABLE b: 503" in buf.getvalue(),
      (rc_ok, rc_bad, asked))
cli_dir = tmp / "cli"
cli_dir.mkdir()
shutil.copy(ROOT / "tools" / "data_files.py", cli_dir)
(cli_dir / "data_files.json").write_text(json.dumps({"files": {"f.csv": {"url": "http://127.0.0.1:9/f.csv", "sha256": "0" * 64}}}), encoding="utf-8")
src_cli = (cli_dir / "data_files.py").read_text(encoding="utf-8").replace("WAITS_CI, WAITS = (5, 15, 45, 90, 180), (5,)", "WAITS_CI, WAITS = (), ()")
(cli_dir / "data_files.py").write_text(src_cli, encoding="utf-8")
pr1 = subprocess.run([sys.executable, str(cli_dir / "data_files.py")], capture_output=True, timeout=120,
                     env={**os.environ, "ECONOMETRICS_TEST_DATA": str(tmp / "cli_cache"), "no_proxy": "*"})
check("  ... and that code reaches the shell: the program run on a list whose file cannot be had ends with 1",
      pr1.returncode == 1 and b"UNAVAILABLE f.csv" in pr1.stdout, (pr1.returncode, pr1.stdout[-200:], pr1.stderr[-200:]))
yml = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
jobs = {"test": yml[yml.index("\n  test:"):yml.index("\n  arch-8:")], "windows": yml[yml.index("\n  windows:"):]}
key = {j: re.findall(r"key: (test-data-\S+ .*|test-data-.*)", t) for j, t in jobs.items()}
order = ("actions/cache/restore@", "python tools/data_files.py", "actions/cache/save@", "- name: Install dependencies",
         "- name: Test suites", "- name: Worked examples run end to end")
check("the workflow, in the two jobs that run the suites and the examples: the cache is read, what it lacks is downloaded "
      "and saved, all before the dependencies are installed; the folder reaches the next steps; one key per job, by the "
      "system and the hash of the list; a cache that fails stops nothing, a download that fails does",
      lambda: all([t.count(o) for o in order] == [1] * 6 and [t.index(o) for o in order] == sorted(t.index(o) for o in order)
                  and 'echo "ECONOMETRICS_TEST_DATA=$RUNNER_TEMP/test-data" >> "$GITHUB_ENV"' in t
                  and t.count("continue-on-error: true") == 2 for t in jobs.values())
      and all(len(k) == 2 and len(set(k)) == 1 and "runner.os" in k[0] and "hashFiles(" in k[0] for k in key.values())
      and "'tools/data_files.json'" in key["test"][0] and "'econometric skills/tools/data_files.json'" in key["windows"][0], key)

lone = tmp / "alone"                               # the tool with a list of one file, already in a folder named with an arrow
arrow = tmp / "dados → teste"
lone.mkdir()
arrow.mkdir()
digest = hashlib.sha256(BLOB).hexdigest()
shutil.copy(ROOT / "tools" / "data_files.py", lone)
(lone / "data_files.json").write_text(json.dumps({"files": {"f.csv": {"url": "http://127.0.0.1:9/f.csv", "sha256": digest}}}),
                                      encoding="utf-8")
(arrow / f"{digest[:16]}-f.csv").write_bytes(BLOB)
pr = subprocess.run([sys.executable, str(lone / "data_files.py")], capture_output=True, timeout=120,
                    env={**os.environ, "ECONOMETRICS_TEST_DATA": str(arrow), "PYTHONIOENCODING": "cp1252:strict", "PYTHONUTF8": "0"})
check("the command with a cp1252 output and a folder whose name has a sign cp1252 lacks: exit 0, with ? for the sign",
      pr.returncode == 0 and b"ok f.csv: " in pr.stdout and b"dados ? teste" in pr.stdout,
      (pr.returncode, pr.stdout[-200:], pr.stderr[-200:]))

folder_in = {j: set(re.findall(r"path: (\S.*test-data\S*)|ECONOMETRICS_TEST_DATA=\"?(\$RUNNER_TEMP/[\w-]+)", t)) for j, t in jobs.items()}
check("  ... the three steps use one folder; the download's own exit code decides (no '|| true' after it); the save runs only "
      "when the cache had nothing, by the id of the step that read it",
      lambda: all(v == {("${{ runner.temp }}/test-data", ""), ("", "$RUNNER_TEMP/test-data")} for v in folder_in.values())
      and all(t.count("path: ${{ runner.temp }}/test-data\n") == 2 and "python tools/data_files.py\n" in t and t.count("id: data\n") == 1
              and "if: ${{ steps.data.outputs.cache-hit != 'true' }}\n        uses: actions/cache/save@" in t for t in jobs.values()), folder_in)
ex06 = (ROOT / "examples" / "06_did_covariates_minimum_wage.py").read_text(encoding="utf-8")
part = ex06[ex06.index("cache = Path("):ex06.index("d = pd.read_csv(cache)")]
os.chdir(tmp)
got06 = {}
fake_df = type("D", (), {"FILES": {"mpdta.csv": {"sha256": SHA}}, "read": staticmethod(lambda n: BLOB)})
for k, before_ in {"no copy": None, "an edited copy": b"edited", "the file": BLOB}.items():
    shutil.rmtree(tmp / ".cache", ignore_errors=True)
    if before_ is not None:
        (tmp / ".cache").mkdir()
        (tmp / ".cache" / "mpdta.csv").write_bytes(before_)
    attempt(lambda: exec(part, {"Path": Path, "hashlib": hashlib, "data_files": fake_df}))
    got06[k] = attempt(lambda: (tmp / ".cache" / "mpdta.csv").read_bytes(), b"none")
os.chdir(here)
cells = [("".join(c["source"])).strip() for c in json.loads((ROOT / "examples" / "06_did_covariates_minimum_wage.ipynb").read_text(encoding="utf-8"))["cells"]
         if c["cell_type"] == "code"]
blocks06 = [b.split("\n", 1)[1].strip() for b in re.split(r"^# %%", ex06, flags=re.M)[1:] if not b.startswith(" [markdown]")]
check("the notebook of example 06 has the same code cells as the script, all of them", cells == blocks06 and len(cells) > 5,
      [(a, b) for a, b in zip(cells, blocks06) if a != b][:1])
check("example 06 checks the copy it keeps in examples/.cache: with none, or with one that was edited, it gets the file again (3 of 3)",
      list(got06.values()) == [BLOB] * 3 and "hashlib.sha256(cache.read_bytes())" in
      (ROOT / "examples" / "06_did_covariates_minimum_wage.ipynb").read_text(encoding="utf-8"), got06)

# ----------------------------------------------------------------------------------- 5. nothing downloads by itself
direct = re.compile(r"urlretrieve\(|urlopen\(|requests\.get\(|raw\.githubusercontent\.com|read_\w+\(\s*[\"']https?:")
probe = ["urllib.request.urlretrieve(URL, p)", "urllib.request.urlopen(u)", "requests.get(u)", 'pd.read_csv("https://x/y.csv")']
mine = [p.relative_to(ROOT).as_posix() for d in ("tests", "examples") for p in sorted((ROOT / d).glob("*"))
        if p.suffix in (".py", ".ipynb") and p.name != Path(__file__).name and direct.search(p.read_text(encoding="utf-8"))]
check("no test and no example (.py or .ipynb) downloads by itself: they go through tools/data_files.py (the pattern sees "
      "the four forms written here)", mine == [] and all(direct.search(x) for x in probe), mine)
used = {p.name for d in ("tests", "examples") for p in (ROOT / d).glob("*.py") if "data_files" in p.read_text(encoding="utf-8")}
check("  ... the replications on the QuantEcon data and example 06 use it, and example 06 is the same code in its notebook",
      {"test_quantecon_replication.py", "06_did_covariates_minimum_wage.py"} <= used
      and 'data_files.read(\\"mpdta.csv\\")' in (ROOT / "examples" / "06_did_covariates_minimum_wage.ipynb").read_text(encoding="utf-8"), used)

for k, v in saved.items():
    os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
