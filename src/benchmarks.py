"""Funciones clásicas de prueba para minimización continua."""

import numpy as np


def rastrigin(x):
    x = np.asarray(x, dtype=float)
    a = 10.0
    return float(a * x.size + np.sum(x**2 - a * np.cos(2.0 * np.pi * x)))


def ackley(x):
    x = np.asarray(x, dtype=float)
    n = x.size
    term1 = -20.0 * np.exp(-0.2 * np.sqrt(np.sum(x**2) / n))
    term2 = -np.exp(np.sum(np.cos(2.0 * np.pi * x)) / n)
    return float(term1 + term2 + np.e + 20.0)


def sphere(x):
    x = np.asarray(x, dtype=float)
    return float(np.sum(x**2))


def rosenbrock(x):
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        raise ValueError("Rosenbrock requiere al menos dos dimensiones.")
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def beale(x):
    x = np.asarray(x, dtype=float)
    if x.size != 2:
        raise ValueError(f"Beale requiere exactamente 2 variables; se recibieron {x.size}.")
    px, py = x
    return float(
        (1.5 - px + px * py) ** 2
        + (2.25 - px + px * py**2) ** 2
        + (2.625 - px + px * py**3) ** 2
    )


def get_benchmark_functions(
    dim_nd=10,
    sphere_bounds=(-5.12, 5.12),
    rosenbrock_bounds=(-5.0, 10.0),
    ackley_bounds=(-5.0, 5.0),
):
    """Devuelve las cinco funciones, dimensiones, dominios y óptimos conocidos.

    Nota: la selección/orden de estas funciones debe contrastarse con la página
    específica solicitada por el docente; aquí se conserva la selección recibida.
    """
    if not isinstance(dim_nd, int) or dim_nd < 2:
        raise ValueError("dim_nd debe ser un entero >= 2.")
    return {
        "rastrigin": {"name": "Rastrigin", "fobj": rastrigin, "dim": dim_nd,
                      "lb": -5.12, "ub": 5.12, "global_min": 0.0},
        "ackley": {"name": "Ackley", "fobj": ackley, "dim": dim_nd,
                   "lb": ackley_bounds[0], "ub": ackley_bounds[1], "global_min": 0.0},
        "sphere": {"name": "Sphere", "fobj": sphere, "dim": dim_nd,
                   "lb": sphere_bounds[0], "ub": sphere_bounds[1], "global_min": 0.0},
        "rosenbrock": {"name": "Rosenbrock", "fobj": rosenbrock, "dim": dim_nd,
                       "lb": rosenbrock_bounds[0], "ub": rosenbrock_bounds[1], "global_min": 0.0},
        "beale": {"name": "Beale", "fobj": beale, "dim": 2,
                  "lb": -4.5, "ub": 4.5, "global_min": 0.0},
    }
