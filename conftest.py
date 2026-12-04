import pytest

from tests.synthetic import make_synthetic_dataset


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    """(annotation_json, image_dir) of a small synthetic dataset."""
    root = tmp_path_factory.mktemp("synth")
    json_path = make_synthetic_dataset(root, n_images=24, seed=1)
    return json_path, root / "images"
