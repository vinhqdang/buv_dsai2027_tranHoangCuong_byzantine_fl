import json
from pathlib import Path

import pandas as pd


def result_path(root, dataset, condition, partition, seed, smoke=False, device="cuda"):
    name = f"{dataset.lower().replace(' ', '_')}_{condition.lower()}_{partition.lower()}_seed{seed}"
    if device == "cpu": name += "_cpu"
    return Path(root) / ("smoke_" + name if smoke else name)


def write_config(path, config, status):
    rows = [f"{key} = {str(value).lower() if isinstance(value, bool) else json.dumps(value)}" for key, value in {**config, "status": status}.items()]
    (path / "run_config.toml").write_text("\n".join(rows) + "\n", encoding="utf-8")


def save_results(path, config, seed, rounds, selections, backdoors):
    if not path.is_dir(): raise FileNotFoundError(path)
    pd.DataFrame([seed]).to_csv(path / "seed_metrics.csv", index=False)
    pd.DataFrame(rounds).to_csv(path / "round_metrics.csv", index=False)
    pd.DataFrame(selections).to_csv(path / "selection_metrics.csv", index=False)
    if backdoors: pd.DataFrame(backdoors).to_csv(path / "backdoor_asr.csv", index=False)
    write_config(path, config, "complete")


def load_result(path):
    import tomllib
    path = Path(path)
    with (path / "run_config.toml").open("rb") as stream: config = tomllib.load(stream)
    if config["status"] != "complete": raise RuntimeError(f"Incomplete result: {path}")
    data = {name: pd.read_csv(path / f"{name}.csv") for name in ["seed_metrics", "round_metrics", "selection_metrics"]}
    backdoor = path / "backdoor_asr.csv"
    if backdoor.exists(): data["backdoor_asr"] = pd.read_csv(backdoor)
    return config, data
