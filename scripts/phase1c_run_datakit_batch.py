"""
Runs datakit OPF for several forecast models one after another (Julia does not like parallel runs).

Usage: python scripts/phase1c_run_datakit_batch.py --base-yaml <yaml> --data-in-dir <dir> --out-dir <dir> --models xgb sarima snaive
"""

import argparse
import subprocess
import sys
import yaml
import os
from pathlib import Path


def build_parser():
    """CLI parser (separate so tests can import it)."""
    parser = argparse.ArgumentParser(description="Run DataKit over multiple models sequentially.")
    parser.add_argument("--base-yaml", type=Path, required=True, help="Base datakit YAML config file")
    parser.add_argument("--data-in-dir", type=Path, required=True, help="Directory containing <model>.csv files")
    parser.add_argument("--out-dir", type=Path, required=True, help="Base directory to save output data")
    parser.add_argument("--models", nargs="+", default=["xgb", "sarima", "snaive", "tgt", "true"], help="Models to evaluate")
    parser.add_argument("--scenarios", type=int, default=None, help="Number of scenarios (auto-detected if omitted)")
    parser.add_argument("--network-name", type=str, required=True, help="Override config network.name from base YAML")
    parser.add_argument("--num-processes", type=int, default=None, help="Override config settings.num_processes from base YAML")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    with open(args.base_yaml, 'r') as f:
        config = yaml.safe_load(f)

    config['network']['name'] = args.network_name
    config['settings']['num_processes'] = int(args.num_processes)

    temp_yaml_path = args.base_yaml.parent / f"temp_batch_{args.network_name}_{os.getpid()}_{args.base_yaml.name}"

    try:
        for model in args.models:
            model_csv = args.data_in_dir / f"{model}.csv"
            
            if not model_csv.exists():
                print(f"Warning: Skipping {model}, file missing: {model_csv}")
                continue
                
            model_out_dir = args.out_dir / model

            print(f"\n{'='*60}")
            print(f"Running DataKit for model: {model}")
            print(f"Output to: {model_out_dir}")
            print(f"{'='*60}\n")

            config['load']['scenario_file'] = str(model_csv)
            config['settings']['data_dir'] = str(model_out_dir)

            print(f"Using network case: {config['network']['name']}")
            print(f"Using num_processes: {config['settings'].get('num_processes', 'unset')}")

            # scenarios from the CSV if not given
            if args.scenarios is not None:
                config['load']['scenarios'] = args.scenarios
            else:
                import pandas as pd
                print(f"Auto-detecting scenario count from {model_csv.name}...")
                df = pd.read_csv(model_csv, usecols=["load_scenario"])
                scenarios = int(df["load_scenario"].max() + 1)
                config['load']['scenarios'] = scenarios
                print(f"-> Detected {scenarios} scenarios.")

            with open(temp_yaml_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False)

            cmd = [sys.executable, "-m", "gridfm_datakit.cli", "generate", str(temp_yaml_path)]

            # Popen to stream the output
            result = subprocess.run(cmd)

            if result.returncode != 0:
                print(f"Error: DataKit failed for model {model} (return code {result.returncode})", file=sys.stderr)
                sys.exit(result.returncode)
            # solve times end up in runtime_data.parquet

    finally:
        if temp_yaml_path.exists():
            temp_yaml_path.unlink()
            
    print("\nBatch generation complete.")


if __name__ == "__main__":
    main()
