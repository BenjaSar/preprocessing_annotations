"""deploy/gpu_lock.py: a release run waits for the shared GPU lock instead of colliding.
Real flock between real processes; no GPU."""

import fcntl
import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "deploy"))

import gpu_lock  # noqa: E402

HOLD_SECONDS = 1.5

_HOLDER = """
import fcntl, sys, time
with open(sys.argv[1], "a") as handle:
    fcntl.flock(handle, fcntl.LOCK_EX)
    print("held", flush=True)
    time.sleep(float(sys.argv[2]))
"""


def _hold_in_another_process(lock: Path, seconds: float) -> subprocess.Popen:
    holder = subprocess.Popen([sys.executable, "-c", _HOLDER, str(lock), str(seconds)],
                              stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline().strip() == "held"
    return holder


def _free(lock: Path) -> bool:
    with open(lock, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(handle, fcntl.LOCK_UN)
        return True


def test_no_declared_lock_takes_nothing(tmp_path):
    with gpu_lock.held(None) as waited:
        assert waited is None
    assert list(tmp_path.iterdir()) == []


def test_a_free_lock_is_taken_at_once_and_held_inside(tmp_path):
    lock = tmp_path / "gpu.lock"
    with gpu_lock.held(lock) as waited:
        assert waited == 0.0
        probe = subprocess.run([sys.executable, "-c",
                                "import fcntl,sys\nh=open(sys.argv[1],'a')\n"
                                "try:\n fcntl.flock(h, fcntl.LOCK_EX|fcntl.LOCK_NB)\nexcept BlockingIOError:\n sys.exit(7)",
                                str(lock)])
        assert probe.returncode == 7  # another process sees it busy
    assert _free(lock)


def test_a_busy_lock_is_waited_for_and_the_wait_is_logged(tmp_path, caplog):
    lock = tmp_path / "gpu.lock"
    holder = _hold_in_another_process(lock, HOLD_SECONDS)
    with caplog.at_level(logging.INFO, logger="gpu_lock"):
        with gpu_lock.held(lock) as waited:
            assert holder.poll() is not None or waited > 0
    holder.wait()
    assert waited >= HOLD_SECONDS / 2
    assert "another GPU job holds it" in caplog.text
    assert "acquired after" in caplog.text


def test_the_lock_is_released_when_the_body_raises(tmp_path):
    lock = tmp_path / "gpu.lock"
    with pytest.raises(RuntimeError):
        with gpu_lock.held(lock):
            raise RuntimeError("pipeline failed")
    assert _free(lock)


def test_an_existing_lock_file_is_not_truncated(tmp_path):
    lock = tmp_path / "gpu.lock"
    lock.write_text("1234")
    with gpu_lock.held(lock):
        pass
    assert lock.read_text() == "1234"


@pytest.mark.parametrize("manifest, expected", [
    ({"gpu_lock": "/x/gpu.lock"}, Path("/x/gpu.lock")),
    ({}, None),
    ({"gpu_lock": ""}, None),
])
def test_lock_path_of_the_manifest(manifest, expected):
    assert gpu_lock.lock_path_of(manifest) == expected


def test_the_release_declares_a_gpu_lock():
    manifest = json.loads((PROJECT_ROOT / "deploy" / "release.json").read_text())
    assert gpu_lock.lock_path_of(manifest) is not None


def test_only_the_pipeline_step_runs_under_the_lock():
    """release.py's main: the pipeline subprocess is inside gpu_lock.held, the
    CPU-only room-combine step is not."""
    source = (PROJECT_ROOT / "deploy" / "release.py").read_text()
    main = source[source.index('if __name__ == "__main__":'):]
    locked = main[main.index("with gpu_lock.held("):main.index("if result.returncode != 0:")]
    assert "subprocess.run(command" in locked
    assert "combine_rooms(" not in locked
