"""Local allocation names must select one distinct direct child of the workspace root."""

from pathlib import Path
import pytest

from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.local import LocalSandboxProvider
from actant.infra.sandbox.registry import SandboxRegistry


@pytest.mark.parametrize("key", ["", "sub/inner", ".", "alias"])
async def test_aliases_never_select_an_existing_local_allocation(tmp_path: Path, stores, key):
    tmp_path = tmp_path / "work"
    tmp_path.mkdir()
    (tmp_path / "actual").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "actual", target_is_directory=True)
    provider = LocalSandboxProvider(tmp_path)
    spec = SandboxSpec()
    registry = SandboxRegistry({"local": provider}, stores.sandboxes)
    with pytest.raises(ValueError):
        await registry.open(key, spec)
    assert await stores.sandboxes.get(key) is None
    assert {p.name for p in tmp_path.iterdir()} == {"actual", "alias"}


@pytest.mark.parametrize("fault", ["other_root", "name", "none"])
async def test_the_local_directory_belongs_to_the_recorded_key(tmp_path: Path, stores, fault):
    base = tmp_path / "base"
    chosen = tmp_path / "other" if fault == "other_root" else base
    path = chosen / ("different" if fault == "name" else "workspace")
    path.mkdir(parents=True)
    provider = LocalSandboxProvider(base)
    registry = SandboxRegistry({"local": provider}, stores.sandboxes)
    spec = SandboxSpec()
    original = await stores.sandboxes.claim(
        "workspace", expected=None, provider_id=str(path), spec=spec
    )
    if fault == "none":
        assert (await registry.attach("workspace")).id == str(path)
    else:
        with pytest.raises(RuntimeError):
            await registry.attach("workspace")
    assert await stores.sandboxes.get("workspace") == original
