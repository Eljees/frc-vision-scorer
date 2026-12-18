"""The match pipeline and the Docker check must resolve the same SAM files."""
import pytest

from web.field.sam3_checkpoint import resolve_sam3_checkpoint


@pytest.mark.parametrize("multiplex,repo,weights", [
    (False, "facebook/sam3", "sam3.pt"),
    (True, "facebook/sam3.1", "sam3.1_multiplex.pt"),
])
def test_downloads_config_and_correct_checkpoint(monkeypatch, multiplex, repo, weights):
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.delenv("SAM3_CHECKPOINT", raising=False)
    calls = []

    def download(repo_id, filename):
        calls.append((repo_id, filename))
        return f"/cache/{filename}"

    monkeypatch.setattr(hub, "hf_hub_download", download)
    assert resolve_sam3_checkpoint(multiplex=multiplex) == f"/cache/{weights}"
    assert calls == [(repo, "config.json"), (repo, weights)]


def test_local_checkpoint_does_not_need_hub(monkeypatch, tmp_path):
    path = tmp_path / "sam3.pt"
    monkeypatch.setenv("SAM3_CHECKPOINT", str(path))
    with pytest.raises(RuntimeError, match="inside the container"):
        resolve_sam3_checkpoint(multiplex=False)
    path.touch()
    assert resolve_sam3_checkpoint(multiplex=False) == str(path)


@pytest.mark.parametrize("missing", ["config.json", "sam3.pt"])
def test_cache_miss_identifies_file_without_leaking_credentials(monkeypatch, missing):
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.delenv("SAM3_CHECKPOINT", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_private")

    def download(repo_id, filename):
        if filename == missing:
            raise OSError("signed URL with hf_private")
        return "/cache/config.json"

    monkeypatch.setattr(hub, "hf_hub_download", download)
    with pytest.raises(RuntimeError) as error:
        resolve_sam3_checkpoint(multiplex=False)
    message = str(error.value)
    assert f"facebook/sam3/{missing}" in message
    assert "HF_TOKEN" in message and "SAM3_CHECKPOINT" in message
    assert "hf_private" not in message
