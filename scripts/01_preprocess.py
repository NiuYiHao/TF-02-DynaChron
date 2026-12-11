import argparse
import sys

import pandas as pd

from dynachron.np5 import preprocess_images
from dynachron.utils import (
    get_project_root,
    load_config,
    seed_everything,
    staged_output,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: Preprocess raw/demo data.")
    parser.add_argument(
        "--config", default="configs/default.yaml", help="Path to config file"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["project"]["seed"])
    root = get_project_root()

    mode = cfg["project"]["mode"]
    if mode == "np5":
        clean_df = preprocess_images(
            root / cfg["paths"]["image_dir"], root / cfg["paths"]["mask_dir"]
        )
    else:
        data_key = {"demo": "demo_data", "full": "raw_data"}[mode]
        input_path = root / cfg["paths"][data_key]
        df = pd.read_csv(input_path, dtype={"sample_id": "string"})
        clean_df = df.dropna().copy()

    out_dir = root / cfg["paths"]["processed_dir"]
    out_path = out_dir / "clean_data.parquet"
    with staged_output(out_path) as tmp:
        clean_df.to_parquet(tmp, engine="pyarrow", index=False)
    sys.stdout.write(
        f"Preprocessing finished ({mode} mode). Saved {len(clean_df)} rows to {out_path}\n"
    )


if __name__ == "__main__":
    main()
