import argparse
import pandas as pd

from dynachron.utils import get_project_root, load_config, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: Preprocess raw/demo data.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to config file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["project"]["seed"])
    root = get_project_root()

    mode = cfg["project"]["mode"]
    data_key = "demo_data" if mode == "demo" else "raw_data"
    input_path = root / cfg["paths"][data_key]

    df = pd.read_csv(input_path)
    clean_df = df.dropna().copy()

    out_dir = root / cfg["paths"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "clean_data.csv"
    clean_df.to_csv(out_path, index=False)
    print(f"Preprocessing finished ({mode} mode). Saved {len(clean_df)} rows to {out_path}")


if __name__ == "__main__":
    main()
