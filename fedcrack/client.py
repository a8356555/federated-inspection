"""What one company runs inside the NVFlare simulator. It is given its own folder and nothing else."""

import argparse
import json
import os
import sys
from pathlib import Path

import nvflare.client as flare
import torch
from nvflare.apis.dxo import MetaKey
from sklearn.metrics import average_precision_score

from fedcrack.data import load_part
from fedcrack.model import CrackNet, predict, train_epoch


def guard_data(own: Path) -> list[str]:
    """Refuse, and record, every file this process opens under the shared data folder but outside its own."""
    data_root = own.parents[2]
    opened: list[str] = []

    def hook(event: str, args: tuple) -> None:
        if event != "open" or not isinstance(args[0], str | bytes | os.PathLike):
            return
        path = Path(os.path.realpath(os.fsdecode(args[0])))
        if path.is_relative_to(data_root):
            opened.append(str(path))
            if not path.is_relative_to(own):
                raise PermissionError(f"{own.name} 不可以讀 {path}")

    sys.addaudithook(hook)
    return opened


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args()
    own = args.data_dir.resolve()

    flare.init()
    site = flare.get_site_name()
    if site != own.name:
        raise PermissionError(f"{site} 拿到了 {own.name} 的資料夾")
    opened = guard_data(own)
    torch.set_num_threads(args.threads)
    x, y = load_part(own, "train")
    val_x, val_y = load_part(own, "val")
    model = CrackNet()

    while flare.is_running():
        received = flare.receive()
        if received is None:
            break
        params, current, total = received.params, received.current_round, received.total_rounds
        if params is None or current is None or total is None:
            raise RuntimeError("NVFlare 送來的模型不完整")
        model.load_state_dict({k: torch.as_tensor(v) for k, v in params.items()})
        score = float(average_precision_score(val_y, predict(model, val_x)))
        # The last round only scores the final merged model.
        if current < total - 1:
            train_epoch(model, x, y, args.seed, current)
        access = {"pid": os.getpid(), "opened": sorted(set(opened))}
        (own / "access.json").write_text(json.dumps(access))
        flare.send(
            flare.FLModel(
                params=model.state_dict(),
                metrics={"val_ap": score},
                meta={MetaKey.NUM_STEPS_CURRENT_ROUND: len(x)},
            )
        )


if __name__ == "__main__":
    main()
