import argparse
import matplotlib.pyplot as plt
import pandas as pd

from dynachron.utils import get_project_root, load_config, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Plot figures.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to config file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["project"]["seed"])
    root = get_project_root()

    input_path = root / cfg["paths"]["results_dir"] / "main_metrics.csv"
    df = pd.read_csv(input_path)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(df["sample_id"].astype(str), df["value"])
    ax.set_xlabel("Sample")
    ax.set_ylabel("Value")
    ax.set_title("Significant Samples")
    fig.tight_layout()

    fig_dir = root / cfg["paths"]["figures_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "Fig1.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Figure saved to {out_path}")


if __name__ == "__main__":
    main()
