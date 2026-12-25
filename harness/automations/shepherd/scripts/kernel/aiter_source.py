"""Print which AITER, and with it which FlyDSL, a campaign's kernels are written on: that of the image, or stack.json's.

AKLR serves no kernel that requires a newer toolchain than the installed one. The kernels of an inference request, whose
next step is a run of a workload, are therefore written on the AITER that the recipe of this workload names. All others
are compared with stack.json's, as in CI.
"""

import json
import os
from pathlib import Path


def aiter_source(code, branch, next_step):
    """`image` or `stack`, for the checkout `code`, its `branch` and the input `then`. Raises ValueError for no workload."""
    if not next_step:
        if branch:
            raise ValueError(
                "a run on a branch needs `then`: its workload says which AITER the kernels run on"
            )
        return "stack"
    try:
        workload = json.loads(next_step)["targets"][0]["workload"]
        model, gpu, framework, _ = workload.split("/")
        recipes = Path(code, "benchmarks/e2e_perf/recipes")
        (recipe,) = recipes.glob(f"*/{gpu}/{framework}/serving.{model}.json")
    except (IndexError, KeyError, ValueError) as error:
        raise ValueError(f"then names no workload with an end-to-end recipe: {next_step!r}") from error
    return json.loads(recipe.read_text()).get("aiter", "image")


if __name__ == "__main__":
    print(aiter_source(os.environ["CODE_UNDER_WORK"], os.environ["CODE_BRANCH"], os.environ["NEXT_STEP"]))
