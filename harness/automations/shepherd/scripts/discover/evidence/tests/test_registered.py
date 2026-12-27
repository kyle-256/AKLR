"""The recipe of a model e2e.yaml does not have is read from the sample's own copy of the runner's registration: the
reader of a sample does not have the runner's file."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("yaml")  # e2e.yaml is read for the workload

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
import check  # noqa: E402

TREE = Path(__file__).resolve().parents[7]
MODEL, WORKLOAD = "dsv41flash-again", "dsv41flash-again/mi355x/sglang/8k1k"


def digest(value):
    """As a plan's digest of the registration is computed (benchmarks/utils/files.py, sha256_json)."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def registered(root, model=MODEL):
    """A sample folder as discover/capture.py leaves it for a registered model: the record and recipe it took."""
    recipe = {"gpus": 4, "launch": {"command": ["sglang", "serve", "--tp", "4"], "env": {}}}
    record = {
        "model": {"id": model, "display_name": "again"},
        "target": {"id": "mi355x"},
        "framework": {"id": "sglang"},
        "family": "DeepSeek",
        "weights": {"repo": "org/again", "revision": "abc123"},
        "hardware": {"gpu_count": 8},
        "concurrency": [1, 48],
        "recipe": recipe,
    }
    (root / "registered").mkdir(parents=True)
    (root / "registered/record.json").write_text(json.dumps(record))
    (root / "registered/recipe.json").write_text(json.dumps(recipe))
    (root / "manifest.json").write_text(json.dumps({"registered": {"sha256": digest(record)}}))
    return root


def test_a_registered_models_recipe_is_the_samples_copy(tmp_path):
    root = registered(tmp_path)
    said = check.recipe_of(TREE, WORKLOAD, root)
    assert said["file"] == str(root / "registered/recipe.json")
    assert (said["framework"], said["gpus"], said["concurrency"], said["isl"]) == ("sglang", 4, [1, 48], 8192)
    # without the sample's folder, or with one that holds no registration, the tree alone says what it defines
    for where in (None, tmp_path / "empty"):
        assert "defines no model" in check.recipe_of(TREE, WORKLOAD, where)


@pytest.mark.parametrize(
    "file, change, said",
    [
        ("record.json", lambda d: d["weights"].update(revision="other"), "is not the one its manifest names"),
        ("recipe.json", lambda d: d.update(gpus=8), "is not the registration's recipe"),
    ],
)
def test_a_copy_that_was_changed_is_not_read(tmp_path, file, change, said):
    path = registered(tmp_path) / "registered" / file
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))
    assert said in check.recipe_of(TREE, WORKLOAD, tmp_path)


def test_a_record_of_another_model_is_not_read(tmp_path):
    root = registered(tmp_path, model="another")
    assert check.recipe_of(TREE, WORKLOAD, root).startswith(f"the sample registers another, not {MODEL}/")


def test_a_model_of_e2e_yaml_is_read_from_the_tree_whatever_the_sample_holds(tmp_path):
    workload = "dsv41flash-fp4-tp4/mi355x/sglang/8k1k"
    root = registered(tmp_path, model="dsv41flash-fp4-tp4")
    said = check.recipe_of(TREE, workload, root)
    assert said == check.recipe_of(TREE, workload) and said["file"].startswith("benchmarks/")
