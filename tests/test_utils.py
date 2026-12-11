from dynachron.utils import get_project_root, load_config, seed_everything


def test_environment_setup():
    root = get_project_root()
    assert (root / "pyproject.toml").exists()
    seed_everything(42)


def test_load_config():
    cfg = load_config()
    assert cfg["project"]["seed"] == 42
    assert cfg["project"]["mode"] == "demo"
    assert "paths" in cfg
    assert "model" in cfg
