import os, time, json, contextlib
try:
    import fcntl
except Exception:
    fcntl = None
from datetime import datetime

def unix_ms() -> int:
    return int(time.time() * 1000)

def repo_root() -> str:
    # Sensors/loggers/_utils.py -> go up 2 to repo root
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def validate_runtime_root(require_cwd: bool = False) -> str:
    root = repo_root()
    required = [
        os.path.join(root, "sensors"),
        os.path.join(root, "data"),
    ]
    missing = [p for p in required if not os.path.isdir(p)]
    if missing:
        raise RuntimeError(
            "Invalid runtime root. Expected to find sensors/data under "
            f"'{root}'. Missing: {', '.join(missing)}"
        )

    if require_cwd:
        cwd = os.path.abspath(os.getcwd())
        if cwd != root:
            raise RuntimeError(
                "Run this command from the glasses runtime root.\n"
                f"Expected: {root}\n"
                f"Current:  {cwd}\n"
                "Fix: cd glasses"
            )
    return root

def raw_sessions_root() -> str:
    return os.path.join(repo_root(), "data", "raw", "sessions")

def logs_root() -> str:
    return os.path.join(repo_root(), "data", "logs")

def new_session_dir(prefix: str = "wear") -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(raw_sessions_root(), f"{prefix}_{ts}")
    os.makedirs(path, exist_ok=True)
    return path

def write_session_json(session_dir: str, meta: dict):
    meta_path = os.path.join(session_dir, "session.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

@contextlib.contextmanager
def i2c_lock(lock_path: str = "/tmp/i2c.lock"):
    if fcntl is None:
        yield
        return
    with open(lock_path, "a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
