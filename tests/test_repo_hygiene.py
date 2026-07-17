"""Guards against committing secrets.

DVC splits remote config in two: `.dvc/config` is committed and holds the bucket URL
and endpoint, while `.dvc/config.local` is gitignored and holds credentials. The split
is easy to break -- `dvc remote modify` without `--local` silently writes the key into
the committed file. These tests make that mistake fail CI instead of reaching a public
repository, where a leaked key cannot be unpublished.
"""

from __future__ import annotations

import configparser
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SECRET_KEYS = {"access_key_id", "secret_access_key", "session_token"}


def test_committed_dvc_config_holds_no_credentials():
    config_path = REPO_ROOT / ".dvc" / "config"
    if not config_path.exists():
        pytest.skip("dvc not initialised")

    parser = configparser.ConfigParser()
    parser.read(config_path)

    found = {
        f"{section}.{key}"
        for section in parser.sections()
        for key in parser[section]
        if key.lower() in SECRET_KEYS
    }
    assert not found, (
        f"{config_path} contains credentials: {sorted(found)}. "
        "Use `dvc remote modify --local` so they land in .dvc/config.local instead."
    )


@pytest.mark.parametrize("path", [".env", ".dvc/config.local"])
def test_secret_files_are_gitignored(path: str):
    if not (REPO_ROOT / path).exists():
        pytest.skip(f"{path} not present")

    result = subprocess.run(
        ["git", "check-ignore", path],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"{path} is NOT gitignored and would be committed"


def test_env_example_exists_and_carries_no_real_password():
    example = REPO_ROOT / ".env.example"
    assert example.exists(), ".env.example should be committed so the setup is reproducible"

    real_env = REPO_ROOT / ".env"
    if not real_env.exists():
        return

    def password_of(text: str) -> str | None:
        for line in text.splitlines():
            if line.startswith("MINIO_ROOT_PASSWORD="):
                return line.split("=", 1)[1].strip()
        return None

    real = password_of(real_env.read_text())
    if real:
        assert real != password_of(example.read_text()), (
            ".env.example holds the same password as the real .env; change one of them"
        )
        assert real not in example.read_text(), "the real password leaked into .env.example"
