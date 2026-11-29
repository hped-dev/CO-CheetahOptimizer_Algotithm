"""Genera curvas de convergencia (mediana y rango intercuartílico)."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "report" / "figures" / "convergence"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def main():
    path = RESULTS_DIR / "curvas_convergencia.csv"
    if not path.exists():
        raise FileNotFoundError("No existe curvas_convergencia.csv. Ejecuta primero python -m experiments.run_experiment")
    curves = pd.read_csv(path)
    required = {"funcion", "configuracion", "run_id", "fes", "best_cost"}
    missing = required.difference(curves.columns)
    if missing:
        raise ValueError(f"Faltan columnas en curvas_convergencia.csv: {sorted(missing)}")

    for function, function_df in curves.groupby("funcion"):
        fig, ax = plt.subplots(figsize=(10, 6))
        for config, config_df in function_df.groupby("configuracion"):
            # Interpolar cada corrida sobre una malla común de FES y resumir
            # con mediana + percentiles 25/75.
            max_fes = int(config_df["fes"].max())
            grid = np.arange(1, max_fes + 1, 10, dtype=int)
            if grid[-1] != max_fes:
                grid = np.append(grid, max_fes)
            interpolated = []
            for _, run in config_df.groupby("run_id"):
                run = run.sort_values("fes").drop_duplicates("fes", keep="last")
                interpolated.append(np.interp(grid, run["fes"], run["best_cost"]))
            values = np.vstack(interpolated)
            median = np.median(values, axis=0)
            q25, q75 = np.percentile(values, [25, 75], axis=0)
            ax.plot(grid, median, label=config)
            ax.fill_between(grid, q25, q75, alpha=0.12)

        ax.set_title(f"Convergencia del Cheetah Optimizer — {function}")
        ax.set_xlabel("Evaluaciones de la función objetivo (FES)")
        ax.set_ylabel("Mejor valor encontrado (mediana)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"convergencia_{function.lower()}.png", dpi=300)
        plt.close(fig)

    print(f"Curvas de convergencia guardadas en {FIGURES_DIR}")


if __name__ == "__main__":
    main()
