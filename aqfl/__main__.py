import argparse
import os
import subprocess
import sys
import tomllib
from pathlib import Path


PROJECT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="AQ-FL single-machine research simulation")
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="run one C6/C7-style simulation")
    run_parser.add_argument("--config", type=Path, required=True)
    run_parser.add_argument("--smoke", action="store_true", help="run one round; save separately")
    run_parser.add_argument("--device", choices=["cuda", "cpu"], help="explicit hardware mode")
    run_parser.add_argument("--condition", choices=["C1", "C2-SF", "C2-LF", "C2-BD1", "C2-BD2"], help="override the configured attack")
    view_parser = commands.add_parser("view", help="display a completed saved result")
    view_parser.add_argument("result", type=Path)
    commands.add_parser("verify", help="run focused package checks")
    args = parser.parse_args()

    if args.command == "verify":
        tests = next((path for path in [Path.cwd() / "tests", PROJECT / "tests"] if path.is_dir()), None)
        if tests is None: parser.error("The aqfl/tests source directory is required for verification.")
        raise SystemExit(subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", str(tests), "-v"]))
    if args.command == "view":
        from .results import load_result
        config, tables = load_result(args.result)
        print(config)
        print(tables["seed_metrics"].round(4).to_string(index=False))
        return

    config_file = args.config.resolve()
    with config_file.open("rb") as stream: config = tomllib.load(stream)
    config["device"] = args.device or config["device"]
    config["condition"] = args.condition or config["condition"]
    config["smoke"] = args.smoke
    config["rounds"] = 1 if args.smoke else config["rounds"]
    config["partition"] = str(config["partition"])
    config["data_root"] = str((config_file.parent / config["data_root"]).resolve())
    config["results_root"] = config_file.parent.parent / "results"
    os.environ["AQFL_DEVICE"] = config["device"]
    from .simulation import run
    print(run(config))


if __name__ == "__main__": main()
