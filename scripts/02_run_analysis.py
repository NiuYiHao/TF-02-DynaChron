import argparse
import pandas as pd

from dynachron.analysis import run_core_algorithm
from dynachron.utils import get_project_root, load_config, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Run core analysis.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to config file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["project"]["seed"])
    root = get_project_root()

    input_path = root / cfg["paths"]["processed_dir"] / "clean_data.csv"
    df = pd.read_csv(input_path)

    res_df = run_core_algorithm(df, threshold=cfg["model"]["threshold"])

    out_dir = root / cfg["paths"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "main_metrics.csv"
    res_df.to_csv(out_path, index=False)
    print(f"Analysis finished. Saved {len(res_df)} rows to {out_path}")


if __name__ == "__main__":
    main()
