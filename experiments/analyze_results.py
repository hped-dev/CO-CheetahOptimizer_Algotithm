from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "report" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def main():
    runs_path = RESULTS_DIR / "resultados_experimentos.csv"
    summary_path = RESULTS_DIR / "resumen_experimentos.csv"

    if not runs_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            f"No se encontraron los CSV en {RESULTS_DIR}. Ejecuta primero 'python -m experiments.run_experiment'."
        )

    df_runs = pd.read_csv(runs_path)
    df_summary = pd.read_csv(summary_path)

    # Asegurar tipos numéricos por si se guardaron formateados en el CSV
    for col in ["best_cost", "tiempo_segundos", "fes_usadas", "iteraciones"]:
        if col in df_runs.columns:
            df_runs[col] = pd.to_numeric(df_runs[col], errors="coerce")

    for col in [
        "mejor_resultado",
        "peor_resultado",
        "mediana",
        "promedio",
        "desviacion_estandar",
        "tiempo_promedio_s",
    ]:
        if col in df_summary.columns:
            df_summary[col] = pd.to_numeric(df_summary[col], errors="coerce")

    print("=== MEJOR CONFIGURACIÓN POR FUNCIÓN (SEGÚN PROMEDIO) ===")
    mejores = (
        df_summary.sort_values("promedio", ascending=True)
        .groupby("funcion", as_index=False)
        .first()
    )
    print(
        mejores[
            ["funcion", "configuracion", "promedio", "desviacion_estandar", "mejor_resultado"]
        ].to_string(index=False)
    )

    # 1. Boxplots por función
    for func, grupo in df_runs.groupby("funcion"):
        orden_cfg = (
            grupo.groupby("configuracion")["best_cost"]
            .mean()
            .sort_values()
            .index.tolist()
        )
        datos_box = [
            grupo[grupo["configuracion"] == cfg]["best_cost"].dropna().to_numpy()
            for cfg in orden_cfg
        ]

        # Evitar error en escala logarítmica si hay valores <= 0
        valores_positivos = np.concatenate([d[d > 0] for d in datos_box if np.any(d > 0)] or [np.array([])])
        usar_log = valores_positivos.size > 0

        if usar_log:
            piso = float(np.min(valores_positivos)) * 0.1
            datos_plot = [np.where(d > 0, d, piso) for d in datos_box]
        else:
            datos_plot = datos_box

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.boxplot(datos_plot, tick_labels=orden_cfg, patch_artist=True)
        if usar_log:
            ax.set_yscale("log")
            ax.set_ylabel("Mejor costo (escala log)")
        else:
            ax.set_ylabel("Mejor costo")

        ax.set_title(f"Sensibilidad de parámetros en {func}")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.xticks(rotation=20, ha="right")
        fig.tight_layout()

        out_path = FIGURES_DIR / f"boxplot_{func.lower().replace(' ', '_')}.png"
        fig.savefig(out_path, dpi=300)
        plt.close(fig)

    # 2. Gráfica de tiempo promedio usando la columna correcta
    col_tiempo = "tiempo_promedio_s" if "tiempo_promedio_s" in df_summary.columns else "tiempo_promedio"
    pivot_tiempo = df_summary.pivot(index="funcion", columns="configuracion", values=col_tiempo)

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot_tiempo.plot(kind="bar", ax=ax)
    ax.set_ylabel("Tiempo promedio (s)")
    ax.set_title("Tiempo de ejecución promedio por función y configuración")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()

    tiempo_path = FIGURES_DIR / "tiempo_promedio.png"
    fig.savefig(tiempo_path, dpi=300)
    plt.close(fig)

    print(f"\nGráficas guardadas en: {FIGURES_DIR}")


if __name__ == "__main__":
    main()