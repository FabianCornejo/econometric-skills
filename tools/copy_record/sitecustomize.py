"""Records which copy of the econometrics skill each Python process of a session imported (v2.12.35).

tools/usage_evals.py copies this file into a folder of its own for each session, with a record.json beside it, and puts
that folder on the session's PYTHONPATH: Python runs a module of this name at the start of every process. It writes to the
folder `seen` beside it, one file per process (a process made by fork writes in its parent's), and never to the screen. Not part of the packaged skill.

record.json: names, the modules of the skill (a top-level import of one of them is looked at); copy, the folder of the
copy under measurement, or null. A module counts when causal.py and reporting.py are in its folder: a package of
PyPI called `risk` does not. The line is written at the import, so a script that is killed later leaves it too; what was
loaded another way (a file run directly, importlib) is added when the process ends.

With `copy`, a process that starts without ECONOMETRICS_SKILL_DIR gets it back: sessions take the variable out to run
their script "as the user would" (7 of the 12 of the measurement of v2.12.34), and the script then found the plugin installed on the
computer. A variable set to another folder is left as it is, and the record shows where the modules came from.

Not seen: a process that does not read PYTHONPATH (python -E, -I or -S; a command that changes the variable), and a file
loaded by its path and not kept in sys.modules. A failure here must not reach the session's script, so every step is in a
try; the sitecustomize of the computer, which this one hides, runs as it would, its errors included.
"""


def _start():
    import atexit
    import json
    import os
    import sys
    import time
    from importlib.machinery import PathFinder

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "record.json"), encoding="utf-8") as fh:
        config = json.load(fh)
    names, copy = set(config["names"]), config.get("copy")
    restored = bool(copy) and not os.environ.get("ECONOMETRICS_SKILL_DIR")
    if restored:
        os.environ["ECONOMETRICS_SKILL_DIR"] = copy
    target = os.path.join(here, "seen", f"{os.getpid()}-{time.time_ns()}.jsonl")
    known = set()
    try:
        started_in = os.getcwd()
    except OSError:                                # a folder that was removed
        started_in = ""

    def note(origin):
        try:
            if not origin:
                return
            path = os.path.realpath(origin)
            folder, module = os.path.dirname(path), os.path.splitext(os.path.basename(path))[0]
            if (folder, module) in known or not all(os.path.isfile(os.path.join(folder, f)) for f in ("causal.py", "reporting.py")):
                return
            with open(target, "a", encoding="utf-8") as out:
                if not known:
                    out.write(json.dumps({"argv": [str(x)[:300] for x in getattr(sys, "orig_argv", [])[:6]],
                                          "restored": restored}) + "\n")
                out.write(json.dumps({"folder": folder, "module": module}) + "\n")
            known.add((folder, module))
        except Exception:  # noqa: BLE001
            pass

    class Seen:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if path is None and name in names:
                try:
                    spec = PathFinder.find_spec(name)
                    note(spec.origin if spec else None)
                except Exception:  # noqa: BLE001
                    pass
            return None                            # the import goes on as it would without this file

    def at_end():
        loaded = []
        for m in list(sys.modules.values()):
            try:
                loaded.append(getattr(m, "__file__", None))
            except Exception:  # noqa: BLE001
                pass
        try:                                       # the file run: by now Python has taken __file__ out of __main__
            loaded.append(os.path.join(started_in, sys.argv[0]))
        except Exception:  # noqa: BLE001
            pass
        for origin in loaded:
            if isinstance(origin, str) and origin.endswith(".py"):
                note(origin)

    sys.meta_path.insert(0, Seen)
    atexit.register(at_end)


def _next():
    """The sitecustomize this one hides, if the computer has one, runs as it would, and is the module of that name."""
    import importlib.util
    import os
    import sys
    from importlib.machinery import PathFinder
    here = os.path.normcase(os.path.realpath(os.path.dirname(os.path.abspath(__file__))))
    passed = sys._copy_record = getattr(sys, "_copy_record", set()) | {here}      # with two recorders on the path, both are passed over
    rest = [p for p in sys.path if os.path.normcase(os.path.realpath(p or ".")) not in passed]
    spec = PathFinder.find_spec("sitecustomize", rest)
    if spec and spec.loader:
        sys.modules["sitecustomize"] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)


try:
    _start()
except Exception:  # noqa: BLE001
    pass
_next()
