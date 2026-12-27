"""FedAvg over the three companies with the NVFlare simulator."""

import copy
import json
import os
import shutil
from pathlib import Path

import torch
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.fuel.utils.log_utils import default_log_dict
from nvflare.recipe.sim_env import SimEnv
from nvflare.recipe.utils import set_per_site_config

from fedcrack.data import COMPANIES
from fedcrack.model import CrackNet, new_model

CLIENT = Path(__file__).with_name("client.py")


def fit_federated(sites: Path, workspace: Path, seed: int, rounds: int) -> CrackNet:
    """`sites` holds one folder per company; each client is told only its own."""
    companies = list(COMPANIES.values())
    # NVFlare reuses an existing workspace, so an interrupted run could leave an old model behind.
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    start = workspace / "start.pt"
    torch.save(new_model(seed).state_dict(), start)
    # Full logs stay in the workspace files; the terminal shows errors only.
    log_config = copy.deepcopy(default_log_dict)
    log_config["handlers"]["consoleHandler"]["level"] = "ERROR"
    log_file = workspace / "log_config.json"
    log_file.write_text(json.dumps(log_config))
    os.environ["PYTHONPATH"] = str(CLIENT.parents[1])

    recipe = FedAvgRecipe(
        name="fedavg",
        model={"class_path": "fedcrack.model.CrackNet", "args": {}},
        initial_ckpt=str(start.resolve()),
        min_clients=len(companies),
        num_rounds=rounds + 1,  # the extra round only scores the last merged model
        train_script=str(CLIENT),
        key_metric="val_ap",
        key_metric_mode="max",
    )
    threads = max(1, (os.cpu_count() or 1) // len(companies))
    set_per_site_config(
        recipe,
        {c: {"train_args": f"--data-dir {(sites / c).resolve()} --seed {seed} --threads {threads}"} for c in companies},
    )
    recipe.execute(
        SimEnv(
            clients=companies,
            num_threads=len(companies),
            workspace_root=str(workspace.resolve()),
            log_config=str(log_file.resolve()),
        )
    )

    found = list(workspace.glob("fedavg/server/**/best_FL_global_model.pt"))
    if len(found) != 1:
        raise RuntimeError(f"NVFlare 沒有留下最佳模型，請看 {workspace} 裡的 log.txt")
    model = CrackNet()
    saved = torch.load(found[0], weights_only=True)
    model.load_state_dict(saved.get("model", saved))
    return model
