"""Build or reuse a fast local-disk virtualenv cache from the project's shared .venv.

Copies runtime site-packages to local disk (default: /root/.cache/feishu-workbuddy-venv,
falling back to /tmp/feishu-workbuddy-venv) while pruning the 59 unused `lark_oapi/api/*`
product suites (~10,000 files) that are never imported by WorkBuddy.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import venv
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SHARED_VENV = PROJECT_DIR / ".venv"
REQUIREMENTS_FILE = PROJECT_DIR / "requirements.txt"

_SKIP_TOP_PREFIXES = (
    "pip",
    "setuptools",
    "pkg_resources",
    "_distutils_hack",
    "distutils-precedence.pth",
    "__pycache__",
)

_NEEDED_IM_V1_MODEL_FILES = frozenset(
    {
        "p2_im_message_receive_v1.py",
        "event_sender.py",
        "event_message.py",
        "mention_event.py",
        "user_id.py",
    }
)


def compute_stamp(req_file: Path = REQUIREMENTS_FILE) -> str:
    h = hashlib.sha256()
    h.update(f"py{sys.version_info.major}.{sys.version_info.minor}:v1:".encode("utf-8"))
    if req_file.is_file():
        h.update(req_file.read_bytes())
    return h.hexdigest()[:24]


def resolve_local_venv_target(explicit: str | None = None) -> Path:
    raw = (explicit or os.environ.get("WORKBUDDY_LOCAL_VENV", "")).strip()
    candidates = (
        [Path(raw).expanduser()]
        if raw
        else [
            Path("/root/.cache/feishu-workbuddy-venv"),
            Path("/tmp/feishu-workbuddy-venv"),
        ]
    )
    for cand in candidates:
        try:
            cand.parent.mkdir(parents=True, exist_ok=True)
            if os.access(cand.parent, os.W_OK):
                return cand
        except OSError:
            continue
    return Path("/tmp/feishu-workbuddy-venv")


def _find_site_packages(venv_dir: Path) -> Path:
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    direct = venv_dir / "lib" / py_ver / "site-packages"
    if direct.is_dir():
        return direct
    matches = sorted((venv_dir / "lib").glob("python*/site-packages"))
    if not matches:
        raise FileNotFoundError(f"site-packages not found under {venv_dir}")
    return matches[0]


def _copy_tree_no_pycache(src: Path, dst: Path) -> None:
    shutil.copytree(
        src,
        dst,
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        dirs_exist_ok=True,
    )


def _copy_pruned_lark_oapi(src_lark: Path, dst_lark: Path) -> None:
    dst_lark.mkdir(parents=True, exist_ok=True)
    for item in src_lark.iterdir():
        if item.name in ("__pycache__", "api"):
            continue
        target = dst_lark / item.name
        if item.is_dir():
            _copy_tree_no_pycache(item, target)
        elif item.is_file() and not item.name.endswith(".pyc"):
            shutil.copy2(item, target)

    # Create thin package dirs + only the IM v1 message receive event models WorkBuddy uses.
    im_model_dst = dst_lark / "api" / "im" / "v1" / "model"
    im_model_dst.mkdir(parents=True, exist_ok=True)
    for pkg_dir in (
        dst_lark / "api",
        dst_lark / "api" / "im",
        dst_lark / "api" / "im" / "v1",
        im_model_dst,
    ):
        (pkg_dir / "__init__.py").write_text("", encoding="utf-8")

    im_model_src = src_lark / "api" / "im" / "v1" / "model"
    for fname in _NEEDED_IM_V1_MODEL_FILES:
        src_file = im_model_src / fname
        if src_file.is_file():
            shutil.copy2(src_file, im_model_dst / fname)


def ensure_local_venv(
    *,
    shared_venv: Path = SHARED_VENV,
    target_venv: Path | None = None,
    req_file: Path = REQUIREMENTS_FILE,
) -> Path:
    target = target_venv if target_venv is not None else resolve_local_venv_target()
    stamp = compute_stamp(req_file)
    py_bin = target / "bin" / "python"
    stamp_file = target / ".workbuddy-venv.stamp"

    if py_bin.is_file() and os.access(py_bin, os.X_OK) and stamp_file.is_file():
        if stamp_file.read_text(encoding="utf-8").strip() == stamp:
            return py_bin

    src_site = _find_site_packages(shared_venv)
    stage = target.parent / f".{target.name}.staging.{os.getpid()}"
    if stage.exists():
        shutil.rmtree(stage, ignore_errors=True)

    try:
        venv.EnvBuilder(with_pip=False, symlinks=True).create(stage)
        dst_site = _find_site_packages(stage)

        for entry in src_site.iterdir():
            name = entry.name
            if any(name == p or name.startswith(p) for p in _SKIP_TOP_PREFIXES):
                continue
            if name.endswith(".pyc"):
                continue
            if name == "lark_oapi" and entry.is_dir():
                _copy_pruned_lark_oapi(entry, dst_site / "lark_oapi")
                continue
            dst_entry = dst_site / name
            if entry.is_dir():
                _copy_tree_no_pycache(entry, dst_entry)
            elif entry.is_file():
                shutil.copy2(entry, dst_entry)

        (stage / ".workbuddy-venv.stamp").write_text(stamp + "\n", encoding="utf-8")

        backup = target.parent / f".{target.name}.old.{os.getpid()}"
        if target.exists():
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            target.rename(backup)
        stage.rename(target)
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)

    return target / "bin" / "python"


def main() -> int:
    try:
        shared_py = SHARED_VENV / "bin" / "python"
        if shared_py.exists():
            real_base_py = Path(os.path.realpath(shared_py))
            cur_real_py = Path(os.path.realpath(sys.executable))
            # Ensure local venv is always created with the exact same base Python major.minor as shared .venv
            expected_py_dir = SHARED_VENV / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
            if (
                not expected_py_dir.is_dir()
                and real_base_py.is_file()
                and real_base_py != cur_real_py
                and os.environ.get("_WORKBUDDY_REEXEC") != "1"
            ):
                env = dict(os.environ, _WORKBUDDY_REEXEC="1")
                os.execve(str(real_base_py), [str(real_base_py), __file__, *sys.argv[1:]], env)

        py_bin = ensure_local_venv()
        print(py_bin)
        return 0
    except Exception as exc:
        print(f"[workbuddy] local venv sync skipped ({exc}); falling back to shared .venv", file=sys.stderr)
        fallback = SHARED_VENV / "bin" / "python"
        if fallback.is_file():
            print(fallback)
            return 0
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
