# SPDX-License-Identifier: MIT
"""Read e2e.yaml and the e2e recipes, one per model, target and serving framework, and a runner's registration of
models e2e.yaml does not have."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml
from utils.files import read_json
from utils.gh import ConfigError
from utils.inferencex import PIN, client

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parents[1]
DEFAULT_CONFIG = APP_DIR / "e2e.yaml"
PROBLEM_POINTS = APP_DIR / "problem_points.yaml"
# What a registered model names of the recipe of one of its <target>/<framework>.
REGISTERED_RECIPE = {"file", "aiter", "public_sha256"}
PLUGIN_SWITCHES = {"sglang": "AKLR_SGLANG_PLUGIN", "vllm": "AKLR_VLLM_PLUGIN"}
# The AITER a recipe's two modes serve on: the image's own (the default), or stack.json's, installed over it, which
# has the aiter.plugin through which AKLR serves AITER's ops.
AITER_SOURCES = ("image", "stack")
TP_FLAGS = ("--tp", "--tp-size", "--tensor-parallel-size", "-tp")
WORKLOAD_INTS = ("isl", "osl", "num_prompts_per_conc", "min_num_prompts")


def positive_int(value) -> bool:
    return type(value) is int and value > 0


def valid_concurrency(concurrency) -> bool:
    return (
        isinstance(concurrency, list)
        and bool(concurrency)
        and all(positive_int(conc) for conc in concurrency)
        and len(set(concurrency)) == len(concurrency)
    )


def check_workloads(workloads, path) -> None:
    if not isinstance(workloads, list) or not workloads:
        raise ConfigError(f"{path} needs workloads as a non-empty list")
    ids = []
    for workload in workloads:
        if not isinstance(workload, dict):
            raise ConfigError(f"{path}: every workload must be a mapping")
        ids.append(validate_id(workload.get("id"), "workload"))
        if not all(positive_int(workload.get(key)) for key in WORKLOAD_INTS):
            raise ConfigError(f"{path}: workload {ids[-1]} needs positive ints {', '.join(WORKLOAD_INTS)}")
        if type(workload.get("seed")) is not int:
            raise ConfigError(f"{path}: workload {ids[-1]} needs an int seed")
        dry_run = workload.get("dry_run_prompts_per_conc")
        if type(dry_run) is not int or dry_run < 0:
            raise ConfigError(f"{path}: workload {ids[-1]} needs dry_run_prompts_per_conc as an int ≥ 0")
    if len(set(ids)) != len(ids):
        raise ConfigError(f"{path}: workload ids must be distinct")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or not isinstance(config.get("models"), dict):
        raise ConfigError(f"{path} needs a models mapping")
    if "client" in config:
        raise ConfigError(f"{path}: the client is the InferenceX checkout {PIN.name} pins; remove client")
    config["client"] = client()
    check_workloads(config.get("workloads"), path)
    for model_id, model in config["models"].items():
        if not valid_concurrency(model.get("concurrency")):
            raise ConfigError(
                f"{path}: model {model_id} needs concurrency as a non-empty list of distinct positive ints"
            )
    return config


def _registered_model(model_id: str, model, path: Path) -> dict:
    """``model`` of the registration file ``path`` with its recipes' files made absolute, or ConfigError. It holds what
    a model of e2e.yaml holds and ``recipes``."""
    where = f"{path}: model {model_id}"
    wanted = {"display_name", "family", "weights", "concurrency", "targets", "recipes"}
    if not isinstance(model, dict) or set(model) != wanted:
        raise ConfigError(f"{where} needs {', '.join(sorted(wanted))} and nothing else")
    weights, targets, recipes = model["weights"], model["targets"], model["recipes"]
    if not isinstance(weights, dict) or not all(
        isinstance(weights.get(key), str) and weights[key] for key in ("repo", "revision")
    ):
        raise ConfigError(f"{where} needs weights with a repo and a revision")
    if not valid_concurrency(model["concurrency"]):
        raise ConfigError(f"{where} needs concurrency as a non-empty list of distinct positive ints")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(model["family"])):
        raise ConfigError(f"{where}: invalid family {model['family']!r}")
    if not isinstance(targets, dict) or not targets or not isinstance(recipes, dict):
        raise ConfigError(f"{where} needs targets and recipes as mappings")
    points = []
    for target_id, target in targets.items():
        if not isinstance(target, dict) or not isinstance(target.get("hardware"), dict):
            raise ConfigError(f"{where}: target {target_id} needs hardware and frameworks")
        if not positive_int(target["hardware"].get("gpu_count")) or not target.get("frameworks"):
            raise ConfigError(f"{where}: target {target_id} needs a gpu_count and frameworks")
        points += [f"{target_id}/{framework}" for framework in target["frameworks"]]
    if sorted(recipes) != sorted(points):
        raise ConfigError(f"{where} needs one recipe for each of {', '.join(points)}, and no other")
    named = {}
    for point, recipe in recipes.items():
        if not isinstance(recipe, dict) or set(recipe) - REGISTERED_RECIPE or not recipe.get("file"):
            raise ConfigError(f"{where}: the recipe of {point} needs file and aiter")
        file = (path.parent / str(recipe["file"])).resolve()
        if not file.is_file():
            raise ConfigError(f"{where}: missing recipe {file}")
        said = read_json(file).get("aiter", "image")
        if recipe.get("aiter") != said or said not in AITER_SOURCES:
            raise ConfigError(
                f"{where}: {point} names the AITER {recipe.get('aiter')!r}, {file.name} {said!r}"
            )
        target_id, framework = point.split("/")
        public = recipe_path(
            {
                "family": model["family"],
                "target": {"id": target_id},
                "framework": {"id": framework},
                "model": {"id": model_id},
            }
        )
        held = hashlib.sha256(public.read_bytes()).hexdigest() if public.is_file() else None
        if recipe.get("public_sha256") != held:
            raise ConfigError(
                f"{where}: the tree's own recipe of {point}, which {file.name} stands for, has the sha256 {held}; "
                f"the registration says {recipe.get('public_sha256')}: compare the two and name the one compared"
            )
        named[point] = {**recipe, "file": str(file)}
    return {**model, "recipes": named}


def register(config: dict, path: str | Path) -> dict:
    """``config`` with the models of the registration file ``path`` added. It is a runner's own, for models the tree
    does not run daily: it adds models and changes none, and a model problem_points.yaml also names has its weights."""
    path = Path(path).resolve()
    said = yaml.safe_load(path.read_text())
    if not isinstance(said, dict) or set(said) != {"models"} or not isinstance(said["models"], dict):
        raise ConfigError(f"{path} needs a models mapping and nothing else")
    points = yaml.safe_load(PROBLEM_POINTS.read_text())["models"] if PROBLEM_POINTS.is_file() else {}
    added = {}
    for model_id, model in said["models"].items():
        validate_id(model_id, "model")
        if model_id in config["models"]:
            raise ConfigError(
                f"{path}: model {model_id} is e2e.yaml's: a registration adds models, it changes none"
            )
        added[model_id] = _registered_model(model_id, model, path)
        if model_id in points and any(
            points[model_id]["weights"].get(key) != model["weights"][key] for key in ("repo", "revision")
        ):
            raise ConfigError(
                f"{path}: model {model_id} has other weights than {PROBLEM_POINTS.name} gives it"
            )
    return {**config, "models": {**config["models"], **added}}


def registered_record(group: dict, recipe: dict) -> dict:
    """What a plan of a registered model took from the registration, for a reader that does not have that file."""
    return {
        **{key: group[key] for key in ("model", "target", "framework", "family", "weights", "hardware")},
        "concurrency": group["workloads"][0]["concurrency"],
        "recipe": recipe,
    }


def validate_id(value, kind: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value):
        raise ConfigError(f"invalid {kind} id {value!r}; use 1–64 lowercase letters, digits, '_' or '-'")
    return value


def group_key(model: str, target: str, framework: str) -> str:
    return f"{model}/{target}/{framework}"


def group_path(model: str, target: str, framework: str) -> Path:
    if framework not in PLUGIN_SWITCHES:
        raise ConfigError(f"invalid framework {framework!r}; use one of {', '.join(PLUGIN_SWITCHES)}")
    return (
        Path("models")
        / validate_id(model, "model")
        / "targets"
        / validate_id(target, "target")
        / "frameworks"
        / framework
    )


def selection(value: str, known: list[str], kind: str) -> set[str]:
    if value == "all":
        return set(known)
    chosen = {item.strip() for item in value.split(",") if item.strip()}
    if unknown := sorted(chosen - set(known)):
        raise ConfigError(f"unknown {kind}: {', '.join(unknown)}; choose from {', '.join(known)} or all")
    return chosen


def model_workloads(config: dict, model: dict) -> list[dict]:
    return [{**workload, "concurrency": model["concurrency"]} for workload in config["workloads"]]


def groups(config: dict, models: str = "all", frameworks: str = "all") -> list[dict]:
    """Every selected model × target × framework group, in e2e.yaml order."""
    model_ids = selection(models, list(config["models"]), "model")
    framework_ids = selection(frameworks, list(PLUGIN_SWITCHES), "framework")
    out = []
    for model_id, model in config["models"].items():
        validate_id(model_id, "model")
        if model_id not in model_ids:
            continue
        for target_id, target in model["targets"].items():
            for framework in target["frameworks"]:
                group_path(model_id, target_id, framework)
                if framework not in framework_ids:
                    continue
                named = model.get("recipes", {}).get(f"{target_id}/{framework}")
                out.append(
                    {
                        **({"recipe_file": named["file"]} if named else {}),
                        "model": {"id": model_id, "display_name": model["display_name"]},
                        "target": {"id": target_id},
                        "framework": {"id": framework},
                        "family": model["family"],
                        "weights": dict(model["weights"]),
                        "hardware": dict(target["hardware"]),
                        "workloads": model_workloads(config, model),
                    }
                )
    return out


def recipe_path(group: dict, root: Path = APP_DIR / "recipes") -> Path:
    if "recipe_file" in group:  # a registered model's
        return Path(group["recipe_file"])
    return (
        root
        / group["family"]
        / group["target"]["id"]
        / group["framework"]["id"]
        / f"serving.{group['model']['id']}.json"
    )


def load_recipe(group: dict, root: Path = APP_DIR / "recipes") -> dict:
    path = recipe_path(group, root)
    if not path.is_file():
        raise ConfigError(f"missing recipe {path}")
    recipe = read_json(path)
    command, gpus = recipe["launch"]["command"], recipe.get("gpus")
    flags = [index for index, arg in enumerate(command[:-1]) if arg in TP_FLAGS]
    if len(flags) != 1 or not positive_int(gpus) or command[flags[0] + 1] != str(gpus):
        raise ConfigError(f"{path}: gpus must equal the one tensor-parallel size in the launch command")
    if gpus > group["hardware"]["gpu_count"]:
        raise ConfigError(f"{path}: gpus {gpus} exceeds the target's {group['hardware']['gpu_count']}")
    if recipe.get("aiter", "image") not in AITER_SOURCES:
        raise ConfigError(f"{path}: aiter must be one of {', '.join(AITER_SOURCES)}")
    return recipe
