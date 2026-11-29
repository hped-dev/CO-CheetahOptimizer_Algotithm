from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "report" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def main():
    runs_path = RESULTS_DIR / "resultados_experimentos.csv"
    if not runs_path.exists():
        raise FileNotFoundError("No existe resultados_experimentos.csv. Ejecuta primero python -m experiments.run_experiment")

    df = pd.read_csv(runs_path)
    required = {"funcion", "configuracion", "best_cost", "tiempo_segundos", "fes_usadas"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas obligatorias en el CSV: {sorted(missing)}")

    for col in ["best_cost", "tiempo_segundos", "fes_usadas"]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    summary = (
        df.groupby(["funcion", "configuracion"], as_index=False)
        .agg(promedio=("best_cost", "mean"), mediana=("best_cost", "median"),
             desviacion_estandar=("best_cost", "std"), mejor=("best_cost", "min"),
             peor=("best_cost", "max"), tiempo_promedio_s=("tiempo_segundos", "mean"),
             fes_min=("fes_usadas", "min"), fes_max=("fes_usadas", "max"))
    )
    summary.to_csv(RESULTS_DIR / "resumen_analisis.csv", index=False, float_format="%.17g")

    print("\n=== MEJOR CONFIGURACIÓN POR FUNCIÓN (MENOR PROMEDIO) ===")
    best = summary.loc[summary.groupby("funcion")["promedio"].idxmin()]
    print(best[["funcion", "configuracion", "promedio", "mediana",
                "desviacion_estandar", "mejor", "tiempo_promedio_s"]].to_string(index=False))

    # Boxplots: se grafican los datos originales. No se sustituyen ceros.
    for function, group in df.groupby("funcion"):
        ordered = (group.groupby("configuracion")["best_cost"].mean()
                   .sort_values().index.tolist())
        values = [group.loc[group["configuracion"] == name, "best_cost"].dropna().to_numpy()
                  for name in ordered]
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.boxplot(values, tick_labels=ordered, showmeans=True)
        ax.set_title(f"Distribución de resultados — {function}")
        ax.set_ylabel("Mejor valor de la función objetivo")
        ax.set_xlabel("Configuración")
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"boxplot_{function.lower()}.png", dpi=300)
        plt.close(fig)

    # Tiempo promedio.
    pivot = summary.pivot(index="funcion", columns="configuracion", values="tiempo_promedio_s")
    fig, ax = plt.subplots(figsize=(12, 6))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("Tiempo promedio por función y configuración")
    ax.set_ylabel("Tiempo (s)")
    ax.set_xlabel("Función")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "tiempo_promedio.png", dpi=300)
    plt.close(fig)

    print(f"\nAnálisis guardado en {RESULTS_DIR / 'resumen_analisis.csv'}")
    print(f"Figuras guardadas en {FIGURES_DIR}")


if __name__ == "__main__":
    main()
