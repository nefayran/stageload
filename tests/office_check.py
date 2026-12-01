"""One check command for a repository's unittest suite (audit H5, card 10762).

    python3 mac/office_check.py [--limit SECONDS] discover -s actions/tests -t .
    python3 mac/office_check.py mac.test_deploy

It sets OFFICE_TEST_GUARD=1, closes stdin (a test whose ffmpeg waited for it held a deploy 6 min), refuses to start a
live tool (Claude, the phone, ssh, uploads, the board and queue wrappers) and cuts any one test at the limit. Other
repositories load the same guard: pytest repos call `install()` from conftest.py, see office_check.install.
"""
import contextlib
import os
import signal
import subprocess
import sys
import unittest

VAR = "OFFICE_TEST_GUARD"
LIMIT_S = 120
# the first word of a command that reaches something live: a model, the phone, another machine, a deploy, a post,
# the board, the queue, sound out loud
LIVE = {
    "claude", "agy", "copilot-run", "codex", "gemini", "adb", "ssh", "scp", "sftp", "rsync", "modal", "gcloud", "gsutil",
    "win-h3", "card-move", "card-picture", "core-task", "core-deploy", "aw-deploy", "studio-deploy", "launchctl",
    "systemctl", "osascript", "open", "afplay", "ffplay", "say", "qlmanage",
}


class GuardError(RuntimeError):
    pass


def active(env=None):
    return (os.environ if env is None else env).get(VAR) == "1"


_allowed = set()


@contextlib.contextmanager
def allow(*names):
    """A test of a wrapper itself (it runs the wrapper against a stub model) names the tool it starts."""
    _allowed.update(names)
    try:
        yield
    finally:
        _allowed.difference_update(names)


def install():
    """Under the guard, subprocess refuses a live tool; stdin of the process is /dev/null."""
    os.environ[VAR] = "1"
    sys.modules["office_check"] = sys.modules[__name__]   # a test's `import office_check` is this module, not a second copy
    fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(fd, 0)
    real = subprocess.Popen.__init__

    def guarded(self, args, *a, **kw):
        argv = [args] if isinstance(args, (str, bytes, os.PathLike)) and not kw.get("shell") else args
        first = os.fsdecode(argv[0] if not isinstance(argv, (str, bytes)) else argv).split()
        word = os.path.basename(first[0]) if first else ""
        gone = os.path.isabs(first[0]) and not os.path.exists(first[0]) if first else False   # cannot start anything
        if word in LIVE and word not in _allowed and not gone:
            raise GuardError(f"office guard: a test started the live tool «{word}» ({VAR}=1); mock it")
        return real(self, args, *a, **kw)

    subprocess.Popen.__init__ = guarded


class Result(unittest.TextTestResult):
    limit = LIMIT_S

    def startTest(self, test):
        def cut(*_):
            raise TimeoutError(f"office check: {test.id()} ran longer than {self.limit} s")
        signal.signal(signal.SIGALRM, cut)
        signal.alarm(self.limit)
        super().startTest(test)

    def stopTest(self, test):
        signal.alarm(0)
        super().stopTest(test)


def main(argv):
    if argv[:1] == ["--limit"]:
        Result.limit = int(argv[1])
        argv = argv[2:]
    install()
    sys.path.insert(0, os.getcwd())
    runner = unittest.TextTestRunner(resultclass=Result, stream=sys.stderr)
    unittest.main(module=None, argv=["office-check", *argv], testRunner=runner)


if __name__ == "__main__":
    main(sys.argv[1:])
