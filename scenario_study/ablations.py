"""Evaluate the four frozen ablations on the archived four-robot test layouts."""

import csv
import hashlib
import json

import numpy as np
import yaml

from .maps import layouts
from .run import ROOT, STEPS, evaluate, metrics, resolve_model_dir


OUT = ROOT / "results/scenario_study/cbf_test"
SEED, N, BATCH = 20261213, 256, 64
DISABLED = {
    "w_o_los_dgcbf": ("use_los_dgcbf", "use_occlusion_head"),
    "w_o_occlusion_head": ("use_occlusion_head",),
    "w_o_role_cutoff": ("use_occluder_graph",),
    "w_o_los_cost": ("use_los_cost",),
}
MAP_FIELDS = ("goal", "tree", "size", "centers", "radii", "valid",
              "rect", "wh", "rect_valid", "level")


def training_records():
    full = yaml.safe_load((resolve_model_dir("los_dgppo_n4_s0") / "config.yaml").read_bytes())
    records = {}
    for method, disabled in DISABLED.items():
        folder = resolve_model_dir(f"{method}_n4_s0")
        raw = (folder / "config.yaml").read_bytes()
        config = yaml.safe_load(raw)
        # The earlier full-model YAML omits the default enabled smooth cutoff.
        expected = dict(full["env_cfg"], use_smooth_cutoff=True)
        expected.update(dict.fromkeys(disabled, False))
        if config != dict(full, variant=method, env_cfg=expected):
            raise ValueError(f"{method}: training configuration differs beyond the expected ablation")
        records[method] = dict(train_seed=config["algo_cfg"]["seed"],
                               best_update=json.loads((folder / "best.json").read_text())["step"],
                               disabled=";".join(disabled), config_sha256=hashlib.sha256(raw).hexdigest())
    return records


def check_map(reference, data):
    digest = hashlib.sha256()
    for key, expected in reference.items():
        actual = data["pos"][:, 0] if key == "start" else data[key]
        np.testing.assert_array_equal(actual, expected, err_msg=f"Unpaired {key}", strict=True)
        digest.update(f"{key}:{actual.dtype}:{actual.shape}".encode())
        digest.update(actual.tobytes())
    return digest.hexdigest()


def main():
    protocol = json.loads((OUT / "protocol.json").read_text())
    if (protocol["pilot"] or protocol["seed"] != SEED or protocol["n"] != N
            or protocol["cases"] != list(STEPS)):
        raise ValueError("Expected the formal four-robot comparison protocol")
    training = training_records()
    rows = []
    for case, steps in STEPS.items():
        reference_file = OUT / f"{case}__los_dgppo.npz"
        with np.load(reference_file, allow_pickle=False) as full:
            if protocol[case]["steps"] != steps or full["pos"].shape != (N, steps, 4, 2):
                raise ValueError(f"{case}: inconsistent horizon or team size")
            reference = dict(start=full["pos"][:, 0], **{k: full[k] for k in MAP_FIELDS})
        states, levels = layouts(case, SEED, N)
        for method in DISABLED:
            data, model = evaluate(states, method, steps, batch=BATCH)
            data["level"] = levels
            map_hash = check_map(reference, data)
            if not np.isfinite(data["pos"]).all() or not np.isfinite(data["cost"]).all():
                raise ValueError(f"{case}/{method}: nonfinite trajectory or cost")
            counts = metrics(data)
            print(case, method, "safe/tree/reach/tree_joint", *(counts[k] for k in ("safe", "tree", "reach", "tree_joint")), flush=True)
            rows.append(dict(case=case, method=method, **counts, eval_seed=SEED, steps=steps,
                             batch_size=BATCH, reference=reference_file.name, map_sha256=map_hash,
                             **training[method], checkpoint=model["checkpoint"],
                             checkpoint_sha256=model["sha256"]))
    with (OUT / "ablations.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
