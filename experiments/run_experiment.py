"""Ejecuta un diseño de experimentos reproducible para Cheetah Optimizer.

Desde la raíz del proyecto:
    python -m experiments.run_experiment
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import get_benchmark_functions
from src.co_algorithm import cheetah_optimizer

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DIMENSION_ND = 10
FUNCIONES = get_benchmark_functions(dim_nd=DIMENSION_ND)

CONFIGURACIONES = [
    # cinco configuraciones por cada una de las cinco funciones.
    # Se modifica un parámetro a la vez respecto de la configuración original.
    {"nombre": "Original", "n": 6, "m": 2, "alpha_scale": 0.0001,
     "r_check_scale": 1.0, "use_improvement_rule": False},
    {"nombre": "Poblacion_media", "n": 10, "m": 2, "alpha_scale": 0.0001,
     "r_check_scale": 1.0, "use_improvement_rule": False},
    {"nombre": "Poblacion_alta", "n": 20, "m": 2, "alpha_scale": 0.0001,
     "r_check_scale": 1.0, "use_improvement_rule": False},
    {"nombre": "Mayor_movimiento", "n": 6, "m": 2, "alpha_scale": 0.0005,
     "r_check_scale": 1.0, "use_improvement_rule": False},
    {"nombre": "Menor_escala_ataque", "n": 6, "m": 2, "alpha_scale": 0.0001,
     "r_check_scale": 0.5, "use_improvement_rule": False},
]

MAX_FES = 3000
REPETICIONES = 5
BASE_SEED = 202600
CURVE_SAMPLE_EVERY = 10  # reduce el tamaño del CSV sin perder la tendencia general


def _sample_curve(curve_fes, curve_best):
    """Conserva puntos cada N FES y siempre conserva el último punto."""
    frame = pd.DataFrame({"fes": curve_fes, "best_cost": curve_best})
    sampled = frame[(frame["fes"] % CURVE_SAMPLE_EVERY == 0) | (frame.index == frame.index[-1])]
    return sampled.drop_duplicates(subset="fes", keep="last")


def ejecutar_experimentos():
    resultados = []
    curvas = []
    total = len(FUNCIONES) * len(CONFIGURACIONES) * REPETICIONES
    assert total == 125, f"El diseño debe ejecutar exactamente 125 corridas, pero calcula {total}."
    actual = 0

    for idx_func, datos_func in enumerate(FUNCIONES.values()):
        print("\n" + "=" * 68)
        print(f"FUNCIÓN: {datos_func['name']} | dimensión={datos_func['dim']} | "
              f"dominio=[{datos_func['lb']}, {datos_func['ub']}]")
        print("=" * 68)

        for cfg in CONFIGURACIONES:
            print(f"\nConfiguración: {cfg['nombre']}")
            for rep in range(1, REPETICIONES + 1):
                actual += 1
                # Misma semilla por función/repetición entre configuraciones:
                # ayuda a controlar parte de la variabilidad aleatoria.
                seed = BASE_SEED + idx_func * 10000 + rep

                start = time.perf_counter()
                out = cheetah_optimizer(
                    fobj=datos_func["fobj"], lb=datos_func["lb"], ub=datos_func["ub"],
                    dim=datos_func["dim"], n=cfg["n"], m=cfg["m"],
                    max_fes=MAX_FES, alpha_scale=cfg["alpha_scale"],
                    r_check_scale=cfg["r_check_scale"],
                    use_improvement_rule=cfg["use_improvement_rule"], seed=seed,
                )
                elapsed = time.perf_counter() - start
                error = max(float(out["best_cost"]) - datos_func["global_min"], 0.0)
                run_id = f"{datos_func['name']}__{cfg['nombre']}__{rep:03d}"

                row = {
                    "run_id": run_id,
                    "funcion": datos_func["name"],
                    "dimension": datos_func["dim"],
                    "lb": datos_func["lb"], "ub": datos_func["ub"],
                    "global_min": datos_func["global_min"],
                    "configuracion": cfg["nombre"], "repeticion": rep,
                    "n": cfg["n"], "m": cfg["m"], "max_fes": MAX_FES,
                    "alpha_scale": cfg["alpha_scale"],
                    "r_check_scale": cfg["r_check_scale"],
                    "use_improvement_rule": cfg["use_improvement_rule"],
                    "seed": seed, "best_cost": float(out["best_cost"]),
                    "error_absoluto": error, "fes_usadas": int(out["fes"]),
                    "iteraciones": int(out["iterations"]),
                    "tiempo_segundos": float(elapsed),
                }
                resultados.append(row)

                sampled = _sample_curve(out["curve_fes"], out["curve_best"])
                for point in sampled.itertuples(index=False):
                    curvas.append({
                        "run_id": run_id, "funcion": datos_func["name"],
                        "configuracion": cfg["nombre"], "repeticion": rep,
                        "seed": seed, "fes": int(point.fes),
                        "best_cost": float(point.best_cost),
                    })

                print(f"[{actual}/{total}] rep={rep:02d} | "
                      f"best={out['best_cost']:.8g} | FES={out['fes']} | {elapsed:.3f}s")

    df_runs = pd.DataFrame(resultados)
    df_curves = pd.DataFrame(curvas)
    df_runs.to_csv(RESULTS_DIR / "resultados_experimentos.csv", index=False, float_format="%.17g")
    df_curves.to_csv(RESULTS_DIR / "curvas_convergencia.csv", index=False, float_format="%.17g")

    summary = (
        df_runs.groupby(["funcion", "dimension", "configuracion", "n", "m",
                         "alpha_scale", "r_check_scale", "use_improvement_rule"],
                        as_index=False)
        .agg(
            repeticiones=("best_cost", "count"),
            mejor_resultado=("best_cost", "min"),
            peor_resultado=("best_cost", "max"),
            mediana=("best_cost", "median"),
            promedio=("best_cost", "mean"),
            desviacion_estandar=("best_cost", "std"),
            error_promedio=("error_absoluto", "mean"),
            tiempo_promedio_s=("tiempo_segundos", "mean"),
            fes_min=("fes_usadas", "min"),
            fes_max=("fes_usadas", "max"),
        )
    )
    summary.to_csv(RESULTS_DIR / "resumen_experimentos.csv", index=False, float_format="%.17g")

    print("\n" + "=" * 68)
    print("EXPERIMENTOS TERMINADOS")
    print(f"Corridas: {len(df_runs)} | Curvas muestreadas: {len(df_curves)} puntos")
    print(f"Resultados: {RESULTS_DIR}")
    print("Verificación FES: máximo observado =", int(df_runs["fes_usadas"].max()))


if __name__ == "__main__":
    ejecutar_experimentos()
