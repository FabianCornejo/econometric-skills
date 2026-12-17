"""v2.12.16: volatility.garch_fit searches the tail shape, compares an EGARCH with the constant-variance model, checks
the asymmetry LR against its two and three most extreme returns and says when a QML parameter is at its bound: the
release's own checks.

The function is tested in the file of its module (T4): tests/test_volatility.py, section "v2.12.16". This file holds
what belongs to the release: the version, the CHANGELOG entry with each measured number once (the measurements are in
claude/scripts/v21216/c2 of the development repository), the constants and the sentences that carry measured numbers
in the docstrings, the warnings, the rules and the reference, the VALIDATION.md row, that risk.var_garch does not ask
for the new starts, and, while 2.12.16 is the current version, that every other file of econometrics/ equals
v2.12.15's (SKILL.md and risk.py included: no routing round, and the VaR is the one of v2.12.15).

Run from the repository root:  python3 tests/test_v21216.py
"""
import hashlib
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import reporting  # noqa: E402
import risk  # noqa: E402
import volatility as vol  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def once(text, words):
    return [w for w in words if text.count(w) != 1]


def flat(f):
    return " ".join((f.__doc__ or "").split())


mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.16 — ", 1)[1].split("\n## v2.12.15 — ", 1)[0] if "## v2.12.16 — " in cl else ""
check("version 2.12.16 or later in reporting.py and the marketplace; the v2.12.16 entry of the CHANGELOG exists, before "
      "v2.12.15's, with no placeholder left in it",
      tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) >= (2, 12, 16)
      and tuple(int(v) for v in mk["version"].split(".")) >= (2, 12, 16) and entry != "" and "@@" not in entry
      and cl.index("## v2.12.16 — ") < cl.index("## v2.12.15 — "), (reporting.SKILL_VERSION, mk["version"]))
_cw = ("6 of 20 series with n 1000, 8 of 20 with n 2500 and 14 of 20 of a GJR (up to 0.35)",
       "the persistence differed by 0.0005 at most", "nu (or eta) = 10, 30, 100 and arch's bound",
       "only when it is more than 0.05 higher", "In 225 GARCH and GJR series in 13 cells",
       "56 fits were more than 0.05 below the best point known and 4 still are",
       "2 of 25 series without ARCH, up to 0.40", "2 of 12 with a skewed t of lambda -0.95", "52 fits changed",
       "none changed in 40 series with ARCH and t(6) or eta 8 innovations", "from 0.2249 and 0.1967 below to the maximum",
       "alpha -700, gamma 993 and nu 2.05", "3,516 below an ordinary optimum", "2 such fits in 500 series",
       "3.07 below a 36-start grid", "comes below 750 returns", "in 44 before and in 11 now",
       "10 of 300 series with n 500 (3.3%), 1 of 100 with n 750 and 0 of 100 with n 1000", "some cell reached 2%",
       "36 of 39 rejections with 2 falls and n 500 (16 with the check of one)", "23 of 26 with n 2000 (13)",
       "34 of 38 (6) and 46 of 46 (22)", "0% to 6.7% of those series (22% to 53% before)",
       "14 of 51 rejections with gamma 0.10 and n 500 (7 before)", "7 of 34 with gamma 0.05 and n 1000 (5)",
       "3 of 34 with gamma 0.25 and n 1000 (2; a design with persistence 1.055", "1 of 80 with gamma 0.10 and n 2000 (0)",
       "26 of 90 fits of the measurement were at a bound, 11 of them in a design without ARCH",
       "6.0% of 500 series with n 1000", "(6.6%)", "8.3% of 300 series with n 2500", "4.0% with `dist=\"skewt\"`",
       "4.3e-4 at most in 64 interior fits", "up to 4.1% at a bound", "3 of 1,440 hard series", "4 of 160 series",
       "1.13 times the time in that cell", "in 300 series", "1.33 times as long", "(1.25 to 1.42 by cell)",
       "2.37 times (2.17 to 2.45", "52 of 225 above", "`risk.var_garch` gives the numbers of v2.12.15")
check("the CHANGELOG entry states each measured number once (the logs: m1b_resumo, m2b_resumo, tempo_sozinho, "
      "perfil_nu_2500, vol19_caso and vol22 of the development repository; p0_resumo and m3_resumo for the rest)",
      once(entry, _cw) == [], once(entry, _cw))
check("the constants: the EGARCH's WARNING below 750 returns, the starts in nu and in eta, up to 3 observations in the "
      "asymmetry check, 1e-6 for a parameter at its bound, and the 0.05 that a start must gain",
      vol.EGARCH_MIN_N == 750 and vol._SHAPE_STARTS == {"nu": (10.0, 30.0, 100.0, 499.0), "eta": (10.0, 30.0, 100.0, 299.0)}
      and vol._WITHOUT_LARGEST_K == 3 and vol._AT_BOUND == 1e-6 and vol._START_GAP == 0.05 and vol._NESTED_TOL == 1e-3)
gdoc, cdoc, mdoc = flat(vol.garch_fit), flat(vol._const_fit), flat(vol._multi_start_fit)
_dw = ("Starts in the tail shape (v2.12.16;", "6 of 20 series (n 1000), 8 of 20 (n 2500) and 14 of 20 of a GJR (up to 0.35)",
       "the persistence differed by 0.0005 at most", '"starts"["shape"]: tried, gap, switch, param, from, to',
       "56 fits of v2.12.15 were more than 0.05 below the best point known and 4 are now",
       "52 fits changed, none ended below v2.12.15's", "went from 0.22 and 0.20 below to the maximum",
       "1.33 times the time of v2.12.15 with t or skewed t errors (1.25 to 1.42 by cell",
       "EGARCH (v2.12.16):", "alpha -700, gamma 993 and nu 2.05 as converged, 3,516 below a 36-start grid",
       "2 such fits in 500 series", "That series then ends 3.07 below the grid", "in 44 with v2.12.15 and in 11 now",
       "3.3% of the series with n 500 (10 of 300), 1% with n 750 (1 of 100) and none with n 1000 (0 of 100)",
       "2.4 times the time of v2.12.15 (2.2 to 2.5 by cell", "With fewer than 750 returns (EGARCH_MIN_N; 500 until v2.12.15)",
       "Several extreme returns (v2.12.16):", 'asymmetry_lr["without_largest_k"]',
       "36 of 39 rejections with 2 falls and n 500 (16 with the check of one alone)", "23 of 26 with n 2000 (13)",
       "34 of 38 (6) and 46 of 46 (22)", "0% to 6.7% of those series (22% to 53% with the check of one)",
       "14 of 51 rejections with gamma 0.10 and n 500 (7 with the check of one)", "7 of 34 with gamma 0.05 and n 1000 (5)",
       "3 of 34 with gamma 0.25 and n 1000 (2; a design with persistence 1.055", "1 of 80 with gamma 0.10 and n 2000 (0)",
       "Bounds of the QML (v2.12.16):", "26 of 90 fits of the measurement, 11 of them in a design without ARCH",
       "up to 4.1% from a sandwich of analytic scores, against 0.04% in the 64 interior fits",
       "for 'garch' and 'gjr' since v2.12.9 and for 'egarch' since v2.12.16")
check("garch_fit's docstring has the four paragraphs of v2.12.16 with their numbers, each once, says that const_llf "
      "exists for the three models, and keeps the history of the one-observation check ('until v2.12.15 the check was "
      "of ONE observation') without saying that the EGARCH has no nested start",
      once(gdoc, _dw) == [] and "until v2.12.15 the check was of ONE observation" in gdoc
      and "With fewer than 500 returns the EGARCH gets a WARNING" not in gdoc, once(gdoc, _dw))
check("_const_fit's docstring has what was measured and closed without code (3 of 1,440; 4 of 160 and 1.13 times; none "
      "of 300, 0.0055 at most), and _multi_start_fit's describes refine and info['shape']",
      once(cdoc, ("v2.12.16: garch_fit calls it for the EGARCH too", "3 of 1,440 hard series", "4 of 160 series",
                  "1.13 times the time in that cell", "none of 300 series (0.0055 at most)")) == []
      and once(mdoc, ("refine (v2.12.16; garch_fit passes True, risk.var_garch does not",
                      'info["shape"]: {"tried", "gap", "switch", "param"')) == [], (cdoc[-600:], mdoc[-500:]))
src = inspect.getsource(vol)
_sw = ("in 3.3% with \"\n                        \"n 500, 1% with 750 and none with 1000)",
       "they also differed by up to 4% from standard errors computed \"\n                        \"from analytic scores in such fits, against 0.04% in the others",
       "5% in 6.0% of 500 series with n = 1000, as often as with symmetric innovations, 6.6%, and in \"\n                    \"8.3% of 300 with n = 2500, against 4.0% with dist='skewt'",
       "With a real asymmetry this warning also comes (see the \"\n                            \"docstring for how often)",
       "claude/scripts/v21216/m1_forma.py of the development repository): fits more than 0.05\n# below the best point known went from 56 to 4 (GARCH, GJR) and from 44 to 11 (EGARCH")
check("the texts printed by garch_fit carry the measured numbers as written in the source: the EGARCH's WARNING (3.3%, "
      "1%, none), the NOTICE at a bound (4% and 0.04%), the EGARCH's skewness warning (6.0%, 6.6%, 8.3%, 4.0%), the "
      "pointer of the warning of several observations to the docstring, and the comment of the starts in the shape "
      "(56 to 4, 44 to 11)", once(src, _sw) == [], once(src, _sw))
rs = inspect.getsource(risk)
check("risk.var_garch calls _multi_start_fit without refine (its VaR is the one of v2.12.15), and garch_fit with it",
      rs.count("_multi_start_fit(am, kind, x * c, nested=nested, extra=extra)") == 1 and "refine" not in rs
      and src.count('nested_alt=getattr(const_fit, "unrefined", None), refine=True)') == 1)
ir = read("econometrics/references/interpretation-rules.md")
sec = ir.split("## Rules added in v2.12.16\n", 1)[1].split("\n## ", 1)[0] if "## Rules added in v2.12.16\n" in ir else ""
sec7 = ir[ir.index("## Rules added in v2.12.7"):ir.index("## Rules added in v2.12.9")]
_iw = ("**A fit whose nu moved is the higher one; do not compare its criteria with an older run.**",
       "in 6 to 14 of 20 series", "(0.0005 at most in the series measured, all with n 1000 or more)",
       "**An EGARCH fitted to fewer than 750 returns is not reported.**", "3.3% of series with n 500 (10 of 300), 1% with 750 (1 of 100) and none with 1000 (0 of 100)",
       "**An asymmetry LR that rests on two or three observations is not evidence of asymmetry either.**",
       "14 of 51 rejections with n 500 and in 1 of 80 with n 2000",
       "**Standard errors at a bound are not read as tests.**", "do not write that a regressor is or is not significant",
       "**Skewed residuals in an EGARCH: refit with the skewed t before reading gamma in a long sample.**",
       "8.3% of series with n 2500 against 4.0%")
check("interpretation-rules.md has the section of v2.12.16 with its five rules and their numbers, each once, before "
      "v2.12.15's; the rule of v2.12.7 keeps its text ('fewer than 500 returns') and points to the new limit",
      once(sec, _iw) == [] and ir.count("## Rules added in v2.12.16\n") == 1
      and ir.index("## Rules added in v2.12.16\n") < ir.index("## Rules added in v2.12.15\n")
      and "fewer than 500 returns" in sec7 and sec7.count("(fewer than 750 since v2.12.16: see its rules below)") == 1,
      once(sec, _iw))
vm = read("econometrics/references/volatility.md")
check("volatility.md says that the check goes on to the 2 and the 3 largest since v2.12.16, with its numbers, and keeps "
      "the measured limit of the check of one (25% to 48%)",
      once(vm, ('`asymmetry_lr["without_largest_k"]`', "0% to 6.7% of series", "14 of 51 rejections with n 500",
                "Until v2.12.15 the check was of one observation", "25% to 48% of symmetric samples")) == []
      and 'asymmetry_lr["without_largest"]' in vm)
va = read("VALIDATION.md")
rows = [[c.strip() for c in ln.split("|")[1:-1]] for ln in va.split("\n") if ln.startswith("| `volatility.garch_fit`")]
check("VALIDATION.md: garch_fit stays level A and its row names the references of v2.12.16 (the profile over nu, the "
      "sandwich of analytic scores, the EGARCH's const_llf against scipy); this release's entry (and the summary, "
      "while it is the current version) counts 152 A, 148 B, 9 C and 6 D",
      len(rows) == 1 and rows[0][1] == "A" and len(rows[0]) == 7
      and once(rows[0][5], ("test_volatility.py (v2.12.16):", "an independent profile over nu of a GARCH(1,1)-t",
                            "a sandwich of analytic scores written in the test", "1.4e-4 measured there",
                            "const_llf of an EGARCH-t against the constant-variance t maximised by scipy")) == []
      and (reporting.SKILL_VERSION != "2.12.16" or "level A 152, level B 148, level C 9, level D 6" in va)
      and "A replicated against a fixed reference: 152; B known truth: 148" in entry, rows)
tv = read("tests/test_volatility.py")
check("the module test has the section of v2.12.16 and no longer requires the EGARCH to be without the skewness "
      "warning or without const_llf",
      tv.count("# ============================================================ v2.12.16: the tail shape") == 1
      and "not for an EGARCH (not measured there)" not in tv and "const_llf None)" not in tv)

# review r1 (claude/revisao-v2.12.16-r1.md of the development repository): what the texts now say
_r1c = ("It is no longer absurd, and it is not a fit to report either", "0.0016 for gamma, z = -45",
        "a design with persistence 1.055, where in 8 more of the 34 the check could not be run",
        "a GJR that ends on alpha + gamma = 0 gets none", "8.6% against 5.8%", "1.5 to 1.7 times as long in two cells of 12 series",
        "Normal and GED errors get no start in the shape", "more than 0.1 apart in 38 of 120 checks",
        "`starts[\"gap\"]` is the gain of the starts in alpha and beta alone")
_r1d = ("still not at a maximum", "standard errors that are not usable (0.0016 for gamma, z = -45",
        "a design with persistence 1.055", "The LR of the check fits its GARCH from arch's default start alone",
        "The NOTICE covers those three lower bounds only", "1.5 to 1.7 times in two cells of 12 series",
        "8.6% against 5.8% in another", "read it as tails close to normal, not as an estimate")
wdoc = flat(vol._lr_without_largest)
check("review r1: the CHANGELOG and the docstrings say that the EGARCH series of the fix is still not a fit to report, "
      "name the non-stationary design of one cell, the bounds the NOTICE does not cover, the time with a real "
      "asymmetry, that the GED gets no start in the shape, and that the LR of the check of k observations uses one "
      "start (each phrase once); 'ordinary coefficients' and 'as in garch_fit' are gone",
      once(entry, _r1c) == [] and once(gdoc, _r1d) == [] and "ordinary coefficients" not in entry
      and "as in garch_fit" not in wdoc and "arch's default start alone" in wdoc
      and "not the GED" in mdoc and "then the nested start, then nested_alt's" in mdoc,
      (once(entry, _r1c), once(gdoc, _r1d)))

# every file of econometrics/ but the two scripts and the two references changed equals v2.12.15's (091c5d6; hashed
# from git there, LF)
CHANGED = {"econometrics/scripts/volatility.py", "econometrics/scripts/reporting.py",
           "econometrics/references/interpretation-rules.md", "econometrics/references/volatility.md"}
if reporting.SKILL_VERSION == "2.12.16":
    import subprocess  # noqa: E402
    try:
        ls = subprocess.run(["git", "ls-files", "econometrics"], cwd=ROOT, capture_output=True, text=True, timeout=60)
        files = [f for f in ls.stdout.split("\n") if f] if ls.returncode == 0 and ls.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        files = None
    if files is None:
        files = [p.relative_to(ROOT).as_posix() for p in (ROOT / "econometrics").rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts and "results" not in p.parts]
    files = sorted(f for f in files if f not in CHANGED)
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode() + b"\0" + hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).digest())
    check("every file of econometrics/ but volatility.py, reporting.py, interpretation-rules.md and volatility.md (173) "
          "equals v2.12.15's (SKILL.md and risk.py included: no routing round, the same VaR)",
          len(files) == int("173") and h.hexdigest() == "d8d6423d38ad66fd7012203705ac4629db4f3becad05b9d751bba28a79924b81",
          (len(files), h.hexdigest()))
else:
    print("SKIP the econometrics/ tree check: it holds only while 2.12.16 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
