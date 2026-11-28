
import csv
import statistics
import time
from pathlib import Path

from src.benchmarks import get_benchmark_functions
from src.co_algorithm import cheetah_optimizer

# ==========================================
# RUTAS DEL PROYECTO
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# CONFIGURACION DE LAS FUNCIONES
# ==========================================
# Beale siempre opera en 2 dimensiones [-4.5, 4.5]
# Rastrigin, Ackley, Sphere y Rosenbrock usan dim_nd (ajustable según el experimento)
FUNCIONES = get_benchmark_functions(dim_nd=10)

# ==========================================
# CONFIGURACIONES DE PARAMETROS A EXPLORAR
# ==========================================
# Se parte de la configuración base del CO (n=6, m=2, alpha_scale=0.0001, r_check_scale=1.0)
# y se varía un aspecto a la vez para aislar su efecto en cada función.
CONFIGURACIONES = [
    {
        "nombre": "Original",
        "n": 6,
        "m": 2,
        "alpha_scale": 0.0001,
        "r_check_scale": 1.0,
        "use_improvement_rule": False,
    },
    {
        "nombre": "Poblacion_media",
        "n": 10,
        "m": 2,
        "alpha_scale": 0.0001,
        "r_check_scale": 1.0,
        "use_improvement_rule": False,
    },
    {
        "nombre": "Poblacion_alta",
        "n": 20,
        "m": 2,
        "alpha_scale": 0.0001,
        "r_check_scale": 1.0,
        "use_improvement_rule": False,
    },
    {
        "nombre": "Mayor_movimiento",
        "n": 6,
        "m": 2,
        "alpha_scale": 0.0005,
        "r_check_scale": 1.0,
        "use_improvement_rule": False,
    },
    {
        "nombre": "Menor_escala_ataque",
        "n": 6,
        "m": 2,
        "alpha_scale": 0.0001,
        "r_check_scale": 0.5,
        "use_improvement_rule": False,
    },
]

# ==========================================
# PARAMETROS EXPERIMENTALES GENERALES
# ==========================================
MAX_FES = 3000
REPETICIONES = 5
BASE_SEED = 202600


def ejecutar_experimentos():
    resultados_corridas = []
    total_pruebas = len(FUNCIONES) * len(CONFIGURACIONES) * REPETICIONES
    prueba_actual = 0

    for idx_func, (_, datos_func) in enumerate(FUNCIONES.items()):
        print("\n========================================")
        print(f"FUNCION: {datos_func['name']} (dim={datos_func['dim']}, rango=[{datos_func['lb']}, {datos_func['ub']}])")
        print("========================================")

        for idx_cfg, cfg in enumerate(CONFIGURACIONES, start=1):
            print(f"\nConfiguracion: {cfg['nombre']}")

            for rep in range(1, REPETICIONES + 1):
                prueba_actual += 1
                semilla = BASE_SEED + idx_func * 10000 + idx_cfg * 100 + rep

                t_inicio = time.perf_counter()
                salida = cheetah_optimizer(
                    fobj=datos_func["fobj"],
                    lb=datos_func["lb"],
                    ub=datos_func["ub"],
                    dim=datos_func["dim"],
                    n=cfg["n"],
                    m=cfg["m"],
                    max_fes=MAX_FES,
                    alpha_scale=cfg["alpha_scale"],
                    r_check_scale=cfg["r_check_scale"],
                    use_improvement_rule=cfg["use_improvement_rule"],
                    seed=semilla,
                )
                duracion = time.perf_counter() - t_inicio

                fila = {
                    "funcion": datos_func["name"],
                    "dimension": datos_func["dim"],
                    "lb": datos_func["lb"],
                    "ub": datos_func["ub"],
                    "configuracion": cfg["nombre"],
                    "repeticion": rep,
                    "n": cfg["n"],
                    "m": cfg["m"],
                    "max_fes": MAX_FES,
                    "alpha_scale": cfg["alpha_scale"],
                    "r_check_scale": cfg["r_check_scale"],
                    "use_improvement_rule": cfg["use_improvement_rule"],
                    "seed": semilla,
                    "best_cost": float(salida["best_cost"]),
                    "fes_usadas": int(salida["fes"]),
                    "iteraciones": int(salida["iterations"]),
                    "tiempo_segundos": float(duracion),
                }
                resultados_corridas.append(fila)

                print(
                    f"  [{prueba_actual}/{total_pruebas}] Rep {rep}/{REPETICIONES} | "
                    f"Best: {fila['best_cost']:.10f} | FEs: {fila['fes_usadas']} | "
                    f"Tiempo: {duracion:.4f}s"
                )

    csv_corridas = RESULTS_DIR / "resultados_experimentos.csv"
    campos_corridas = list(resultados_corridas[0].keys()) if resultados_corridas else []
    with open(csv_corridas, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=campos_corridas)
        writer.writeheader()
        for r in resultados_corridas:
            fila_csv = dict(r)
            fila_csv["best_cost"] = f"{r['best_cost']:.10f}"
            writer.writerow(fila_csv)

    resumen_filas = []
    for _, datos_func in FUNCIONES.items():
        nombre_func = datos_func["name"]
        sub_func = [r for r in resultados_corridas if r["funcion"] == nombre_func]

        for cfg in CONFIGURACIONES:
            grupo = [r for r in sub_func if r["configuracion"] == cfg["nombre"]]
            costos = [r["best_cost"] for r in grupo]
            tiempos = [r["tiempo_segundos"] for r in grupo]

            desv = statistics.stdev(costos) if len(costos) > 1 else 0.0

            resumen_filas.append({
                "funcion": nombre_func,
                "dimension": datos_func["dim"],
                "configuracion": cfg["nombre"],
                "n": cfg["n"],
                "m": cfg["m"],
                "alpha_scale": cfg["alpha_scale"],
                "r_check_scale": cfg["r_check_scale"],
                "use_improvement_rule": cfg["use_improvement_rule"],
                "repeticiones": len(grupo),
                "mejor_resultado": f"{min(costos):.10f}",
                "peor_resultado": f"{max(costos):.10f}",
                "mediana": f"{statistics.median(costos):.10f}",
                "promedio": f"{statistics.mean(costos):.10f}",
                "desviacion_estandar": f"{desv:.10f}",
                "tiempo_promedio_s": f"{statistics.mean(tiempos):.4f}",
            })

    csv_resumen = RESULTS_DIR / "resumen_experimentos.csv"
    campos_resumen = list(resumen_filas[0].keys()) if resumen_filas else []
    with open(csv_resumen, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=campos_resumen)
        writer.writeheader()
        writer.writerows(resumen_filas)

    print("\n========================================")
    print("EXPERIMENTOS COMPLETADOS")
    print("========================================")
    print(f"Total de corridas: {len(resultados_corridas)}")
    print(f"Corridas guardadas en: {csv_corridas}")
    print(f"Resumen guardado en:   {csv_resumen}")


if __name__ == "__main__":
    ejecutar_experimentos()