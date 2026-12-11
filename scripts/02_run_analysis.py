import argparse
import sys

import pandas as pd

from dynachron.analysis import run_core_algorithm
from dynachron.np5 import run_reconstruction
from dynachron.utils import (
    get_project_root,
    load_config,
    seed_everything,
    staged_output,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Run core analysis.")
    parser.add_argument(
        "--config", default="configs/default.yaml", help="Path to config file"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["project"]["seed"])
    root = get_project_root()

    input_path = root / cfg["paths"]["processed_dir"] / "clean_data.parquet"
    df = pd.read_parquet(input_path, engine="pyarrow")

    if cfg["project"]["mode"] == "np5":
        res_df = run_reconstruction(df, root, cfg)
    else:
        res_df = run_core_algorithm(df, threshold=cfg["model"]["threshold"])

    out_dir = root / cfg["paths"]["results_dir"]
    out_path = out_dir / "main_metrics.csv"
    with staged_output(out_path) as tmp:
        res_df.to_csv(tmp, index=False)
    sys.stdout.write(f"Analysis finished. Saved {len(res_df)} rows to {out_path}\n")


if __name__ == "__main__":
    main()
