import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os

def plot_metrics(log_path, save_dir=None):
    print("[DEPRECATED] scripts/plot_metrics.py is legacy. Prefer: python -m scripts.plot.make_all")
    df = pd.read_csv(log_path)

    # Support current logger schema first, then legacy fallbacks.
    y_candidates = [
        ("mean_reward", "reward"),
        ("diesel_liters", "fuel"),
    ]
    required = []
    for primary, legacy in y_candidates:
        if primary in df.columns:
            required.append(primary)
        elif legacy in df.columns:
            required.append(legacy)
        else:
            raise ValueError(
                f"Missing both '{primary}' and legacy '{legacy}' in {log_path}"
            )

    # Determine x-axis (timesteps)
    if "timestep" in df.columns:
        x = df["timestep"]
    elif "step" in df.columns:
        x = df["step"]
    else:
        x = range(len(df))
    x_title = "Timesteps"

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    # Plot rewards vs. timesteps and fuel vs. timesteps
    for y_col in required:
        plt.figure(figsize=(8, 6))
        plt.plot(x, df[y_col], linewidth=2)
        plt.xlabel(x_title)
        plt.ylabel(y_col)
        plt.title(f"{y_col.capitalize()} vs {x_title}")
        plt.grid(True, linestyle='--', alpha=0.7)

        if save_dir:
            save_path = os.path.join(save_dir, f'{y_col}_vs_{x_title}.png')
            plt.savefig(save_path, dpi=300, bbox_inches="tight")

        plt.show()
        plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot energy flows over time")
    parser.add_argument("log_path", type=str, help="Path to CSV log file")
    parser.add_argument("--save_dir", type=str, default=None, help="Optional directory to save plots")
    args = parser.parse_args()

    plot_metrics(args.log_path, args.save_dir)
