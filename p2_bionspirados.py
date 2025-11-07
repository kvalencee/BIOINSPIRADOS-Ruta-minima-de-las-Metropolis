# -*- coding: utf-8 -*-
"""p2_bionspirados - VERSIÓN CORRECTA según los PDFs

Implementación EXACTA del Algoritmo Genético Híbrido según la práctica
"""

import random
import math
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from tqdm import tqdm
import time

costos = np.array([
    #   NY     LA     CHI    HOU    PHX    PHI    SD     DAL    SF     AUS    LV
    [0.00, 61.82, 18.54, 37.52, 54.08, 1.88, 59.98, 32.82, 69.42, 36.76, 60.26],  # NY
    [61.82, 0.00, 50.84, 33.62, 7.50, 59.88, 2.76, 28.84, 7.78, 28.14, 5.80],  # LA
    [18.54, 50.84, 0.00, 26.74, 43.38, 18.60, 49.28, 22.00, 58.70, 23.36, 49.30],  # Chicago
    [37.52, 33.62, 26.74, 0.00, 26.16, 35.56, 32.06, 4.80, 41.50, 3.26, 32.08],  # Houston
    [54.08, 7.50, 43.38, 26.16, 0.00, 52.06, 7.32, 21.38, 15.34, 20.68, 5.92],  # Phoenix
    [1.88, 59.88, 18.60, 35.56, 52.06, 0.00, 57.96, 30.86, 67.38, 34.80, 58.30],  # Philadelphia
    [59.98, 2.76, 49.28, 32.06, 7.32, 57.96, 0.00, 27.28, 10.62, 26.58, 6.76],  # San Diego
    [32.82, 28.84, 22.00, 4.80, 21.38, 30.86, 27.28, 0.00, 36.72, 4.02, 27.30],  # Dallas
    [69.42, 7.78, 58.70, 41.50, 15.34, 67.38, 10.62, 36.72, 0.00, 36.02, 12.14],  # San Francisco
    [36.76, 28.14, 23.36, 3.26, 20.68, 34.80, 26.58, 4.02, 36.02, 0.00, 26.60],  # Austin
    [60.26, 5.80, 49.30, 32.08, 5.92, 58.30, 6.76, 27.30, 12.14, 26.60, 0.00],  # Las Vegas
], dtype=float)

n_ciudades = costos.shape[0]
nombres = ["New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
           "Philadelphia", "San Diego", "Dallas", "San Francisco", "Austin", "Las Vegas"]

# Ventanas de tiempo de la práctica (a,b). Para "sin ventanas" usaremos (-inf, inf)
ventanas = [
    (-np.inf, np.inf),  # New York
    (50.0, 90.0),  # Los Angeles
    (15.0, 25.0),  # Chicago
    (30.0, 55.0),  # Houston
    (15.0, 75.0),  # Phoenix
    (5.0, 35.0),  # Philadelphia
    (150.0, 200.0),  # San Diego
    (25.0, 50.0),  # Dallas
    (65.0, 100.0),  # San Francisco
    (120.0, 150.0),  # Austin
    (30.0, 85.0),  # Las Vegas
]

# Coordenadas aproximadas para graficar (lat, lon) solo para visualización
coord = {
    "New York": (40.71, -74.00),
    "Los Angeles": (34.05, -118.24),
    "Chicago": (41.88, -87.63),
    "Houston": (29.76, -95.37),
    "Phoenix": (33.45, -112.07),
    "Philadelphia": (39.95, -75.17),
    "San Diego": (32.72, -117.16),
    "Dallas": (32.78, -96.80),
    "San Francisco": (37.77, -122.42),
    "Austin": (30.27, -97.74),
    "Las Vegas": (36.17, -115.14),
}
coords_array = np.array([coord[n] for n in nombres])


# -----------------------------
# Utilidades de ruta y aptitud
# -----------------------------
def costo_distancia_pura(ruta, costos):
    s = 0.0
    for i in range(len(ruta)):
        a = ruta[i]
        b = ruta[(i + 1) % len(ruta)]
        s += costos[a, b]
    return s


def costo_con_ventanas(ruta, costos, ventanas, penalizacion_tardia=1e6):
    tiempo = 0.0
    total = 0.0
    for i in range(len(ruta)):
        a = ruta[i]
        b = ruta[(i + 1) % len(ruta)]
        tiempo += costos[a, b]
        ini, fin = ventanas[b]
        if tiempo < ini:
            espera = ini - tiempo
            tiempo += espera
        if tiempo > fin:
            return penalizacion_tardia + tiempo
        total = tiempo
    return total


def aptitud_ruta(ruta, costos, usar_ventanas, ventanas):
    if usar_ventanas:
        return costo_con_ventanas(ruta, costos, ventanas)
    else:
        return costo_distancia_pura(ruta, costos)


# -----------------------------
# Operadores genéticos
# -----------------------------
def cruce_ciclo(p1, p2):
    # Cycle Crossover (CX) que produce un solo hijo
    n = len(p1)
    hijo = [-1] * n
    usado = [False] * n
    idx = 0
    ciclo = True
    while not all(usado):
        if hijo[idx] == -1:
            inicio = p1[idx]
            val = inicio
            while True:
                hijo[idx] = p1[idx] if ciclo else p2[idx]
                usado[idx] = True
                val = p2[idx]
                idx = p1.index(val)
                if val == inicio:
                    break
            ciclo = not ciclo
        for j in range(n):
            if not usado[j]:
                idx = j
                break
    return hijo


def seleccion_torneo(poblacion, costos, usar_ventanas, ventanas, k=3):
    indices = random.sample(range(len(poblacion)), k)
    mejor = None
    mejor_idx = None
    for i in indices:
        f = aptitud_ruta(poblacion[i], costos, usar_ventanas, ventanas)
        if (mejor is None) or (f < mejor):
            mejor = f
            mejor_idx = i
    return mejor_idx


def mutacion_intercambio(ruta):
    a, b = random.sample(range(len(ruta)), 2)
    ruta[a], ruta[b] = ruta[b], ruta[a]


def vecino_mas_cercanos(i, costos, m):
    """Regresa índices de m ciudades más cercanas a i (excluyendo i)"""
    dist = costos[i].copy()
    orden = np.argsort(dist)
    cercanos = [j for j in orden if j != i][:m]
    return cercanos


def remocion_abruptos(ruta, costos, usar_ventanas, ventanas, m=3):
    """
    IMPLEMENTACIÓN CORRECTA según el PDF:

    Paso 1: Se crea una lista (NEARLIST) que contiene las m ciudades más cercanas a una ciudad actual.
    Paso 2: Se saca la ciudad actual de su posición y se inserta antes y después de
            UNA de las ciudades del NEARLIST (seleccionada ALEATORIAMENTE)
    Paso 3: Se calcula el costo de la nueva longitud del recorrido para cada caso.
    Paso 4: Si alguna de las nuevas rutas mejora la ruta original,
            la nueva ruta sustituye a la ruta original en la población.
    Paso 5: Los pasos anteriores se repiten para cada ciudad en el recorrido.
    """
    n = len(ruta)
    ruta_actual = ruta[:]
    costo_actual = aptitud_ruta(ruta_actual, costos, usar_ventanas, ventanas)

    # Paso 5: Repetir para cada ciudad en el recorrido
    for pos in range(n):
        ciudad = ruta_actual[pos]

        # Paso 1: Crear NEARLIST con las m ciudades más cercanas
        cercanos = vecino_mas_cercanos(ciudad, costos, m)

        # Paso 2: Seleccionar ALEATORIAMENTE una ciudad del NEARLIST
        if len(cercanos) == 0:
            continue
        ciudad_cercana = random.choice(cercanos)

        # Sacar la ciudad actual de su posición
        ruta_sin_ciudad = ruta_actual[:]
        ruta_sin_ciudad.pop(pos)

        # Buscar posición de la ciudad cercana en la ruta sin la ciudad actual
        if ciudad_cercana not in ruta_sin_ciudad:
            continue
        pos_cercana = ruta_sin_ciudad.index(ciudad_cercana)

        # Paso 3: Insertar antes y después, calcular costos
        # Insertar ANTES de la ciudad cercana
        ruta_antes = ruta_sin_ciudad[:pos_cercana] + [ciudad] + ruta_sin_ciudad[pos_cercana:]
        costo_antes = aptitud_ruta(ruta_antes, costos, usar_ventanas, ventanas)

        # Insertar DESPUÉS de la ciudad cercana
        ruta_despues = ruta_sin_ciudad[:pos_cercana + 1] + [ciudad] + ruta_sin_ciudad[pos_cercana + 1:]
        costo_despues = aptitud_ruta(ruta_despues, costos, usar_ventanas, ventanas)

        # Paso 4: Si alguna mejora, sustituir
        if costo_antes < costo_actual:
            ruta_actual = ruta_antes
            costo_actual = costo_antes
        elif costo_despues < costo_actual:
            ruta_actual = ruta_despues
            costo_actual = costo_despues

    return ruta_actual


# -----------------------------
# Algoritmo Genético Híbrido
# -----------------------------
def algoritmo_genetico_hibrido(costos, usar_ventanas, ventanas,
                               tam_pobl=60, generaciones=100,
                               prob_mut=0.20, prob_mezcla=0.10,
                               m_abruptos=3, semilla=None):
    if semilla is not None:
        random.seed(semilla)
        np.random.seed(semilla)

    n = costos.shape[0]

    # PASO 1: Generación aleatoria de la población inicial
    print("   ⚙️  Generando población inicial...")
    poblacion = []
    for _ in range(tam_pobl):
        ruta = list(range(n))
        random.shuffle(ruta)
        poblacion.append(ruta)

    # PASO 2: Aplicar Remoción de Abruptos a todas las rutas en la población inicial
    print("   ⚙️  Aplicando Remoción de Abruptos a población inicial...")
    poblacion_mejorada = []
    for r in tqdm(poblacion, desc="      Mejorando", leave=False, ncols=70):
        poblacion_mejorada.append(remocion_abruptos(r, costos, usar_ventanas, ventanas, m_abruptos))
    poblacion = poblacion_mejorada

    # Ciclo principal
    mejor_global = None
    mejor_valor = float('inf')

    # PASO 6: Repetir pasos 3, 4, y 5 hasta el final del número especificado de generaciones
    pbar = tqdm(range(generaciones), desc="   🧬 Evolución", unit="gen", ncols=80)

    for g in pbar:
        nueva_poblacion = []

        # PASO 3: Selección, cruce, y mejora
        while len(nueva_poblacion) < tam_pobl:
            # Selección de padres aleatoriamente (por torneo)
            i1 = seleccion_torneo(poblacion, costos, usar_ventanas, ventanas)
            i2 = seleccion_torneo(poblacion, costos, usar_ventanas, ventanas)
            p1 = poblacion[i1]
            p2 = poblacion[i2]

            # Aplicar Cycle crossover (CX) y generar UN descendiente
            hijo = cruce_ciclo(p1, p2)

            # Evaluar aptitud del descendiente
            # (se evalúa implícitamente en el paso 4)

            # Aplicar la heurística "Remoción de Abruptos" al descendiente
            hijo = remocion_abruptos(hijo, costos, usar_ventanas, ventanas, m_abruptos)

            # PASO 4: Ordenar padres y descendiente según aptitud
            # y pasar los dos mejores a la siguiente generación
            familia = [p1, p2, hijo]
            familia.sort(key=lambda r: aptitud_ruta(r, costos, usar_ventanas, ventanas))
            nueva_poblacion.extend(familia[:2])

        # PASO 5: Generar una ruta aleatoria bajo cierta prob e insertarla en la población
        # (Mutación con probabilidad prob_mezcla)
        for i in range(len(nueva_poblacion)):
            if random.random() < prob_mezcla:
                ale = list(range(n))
                random.shuffle(ale)
                nueva_poblacion[i] = ale

        # Evaluar mejor global
        for r in nueva_poblacion:
            f = aptitud_ruta(r, costos, usar_ventanas, ventanas)
            if f < mejor_valor:
                mejor_valor = f
                mejor_global = r[:]

        poblacion = nueva_poblacion

        # Actualizar barra de progreso
        pbar.set_postfix({'💰 Mejor': f'{mejor_valor:.2f}'})

    pbar.close()
    return mejor_global, mejor_valor


# -----------------------------
# Experimentos
# -----------------------------
def ejecutar_experimentos(usar_ventanas, repeticiones=5, generaciones=100, semilla_base=123):
    resultados = []
    mejores_rutas = []
    print(f"\n{'=' * 70}")
    print(f"  Ejecutando {repeticiones} corridas {'CON' if usar_ventanas else 'SIN'} ventanas de tiempo")
    print(f"  ({generaciones} generaciones por corrida)")
    print(f"{'=' * 70}\n")

    for i in range(repeticiones):
        print(f"\n🔄 CORRIDA {i + 1}/{repeticiones}")
        print("-" * 70)
        sem = semilla_base + i

        inicio = time.time()
        ruta, valor = algoritmo_genetico_hibrido(
            costos=costos,
            usar_ventanas=usar_ventanas,
            ventanas=ventanas if usar_ventanas else [(-np.inf, np.inf)] * n_ciudades,
            tam_pobl=60,
            generaciones=generaciones,
            prob_mut=0.20,
            prob_mezcla=0.10,
            m_abruptos=3,
            semilla=sem
        )
        fin = time.time()

        resultados.append(valor)
        mejores_rutas.append(ruta)
        print(f"   ✅ Resultado: {valor:.4f} | ⏱️  Tiempo: {fin - inicio:.1f}s")

    return resultados, mejores_rutas


def imprimir_resumen(resultados, titulo):
    arr = np.array(resultados, dtype=float)
    print("\n" + "=" * 70)
    print(f"   📊 {titulo}")
    print("=" * 70)
    print(f"  🏆 Mejor:     {arr.min():.4f}")
    print(f"  📊 Promedio:  {arr.mean():.4f}")
    print(f"  📉 Peor:      {arr.max():.4f}")
    print(f"  📏 Desv.Est:  {arr.std():.4f}")
    print("=" * 70)


def mostrar_ruta(ruta, titulo):
    x = coords_array[:, 1]
    y = coords_array[:, 0]
    plt.figure(figsize=(12, 9))
    plt.scatter(x, y, s=150, c='red', zorder=5, edgecolors='black', linewidth=2)
    for i, name in enumerate(nombres):
        plt.text(x[i] + 0.8, y[i] + 0.8, name, fontsize=10, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

    # dibujar ruta
    for i in range(len(ruta)):
        a = ruta[i]
        b = ruta[(i + 1) % len(ruta)]
        plt.plot([x[a], x[b]], [y[a], y[b]], 'b-', linewidth=2.5, alpha=0.6)
        mid_x = (x[a] + x[b]) / 2
        mid_y = (y[a] + y[b]) / 2
        dx = x[b] - x[a]
        dy = y[b] - y[a]
        plt.arrow(mid_x, mid_y, dx * 0.1, dy * 0.1, head_width=0.8, head_length=0.5,
                  fc='blue', ec='blue', alpha=0.5, linewidth=1.5)

    plt.title(titulo, fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("Longitud", fontsize=13)
    plt.ylabel("Latitud", fontsize=13)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()

    filename = f"{titulo.replace(' ', '_')}.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Gráfico guardado: {filename}")


# -----------------------------
# PROGRAMA PRINCIPAL
# -----------------------------
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("  🧬 ALGORITMO GENÉTICO HÍBRIDO PARA TSP-TW")
    print("  📚 Práctica 2 - Algoritmos Bioinspirados")
    print("  ✅ Implementación según PDFs de la clase")
    print("=" * 70)

    inicio_total = time.time()

    # EXPERIMENTO 1: Con ventanas de tiempo
    print("\n\n" + "🔴" * 35)
    print("  EXPERIMENTO 1: CON VENTANAS DE TIEMPO")
    print("🔴" * 35)
    res_tw, rutas_tw = ejecutar_experimentos(usar_ventanas=True, repeticiones=5, generaciones=100, semilla_base=1000)
    imprimir_resumen(res_tw, "RESULTADOS CON VENTANAS DE TIEMPO")
    mejor_idx_tw = int(np.argmin(res_tw))
    print(f"\n  🏆 Mejor ruta encontrada:")
    ruta_str = ' → '.join([nombres[i] for i in rutas_tw[mejor_idx_tw]])
    print(f"     {ruta_str}")
    print(f"\n  💰 Costo total: {res_tw[mejor_idx_tw]:.4f}")

    # EXPERIMENTO 2: Sin ventanas de tiempo
    print("\n\n" + "🟢" * 35)
    print("  EXPERIMENTO 2: SIN VENTANAS DE TIEMPO")
    print("🟢" * 35)
    res_no, rutas_no = ejecutar_experimentos(usar_ventanas=False, repeticiones=5, generaciones=100, semilla_base=2000)
    imprimir_resumen(res_no, "RESULTADOS SIN VENTANAS DE TIEMPO")
    mejor_idx_no = int(np.argmin(res_no))
    print(f"\n  🏆 Mejor ruta encontrada:")
    ruta_str = ' → '.join([nombres[i] for i in rutas_no[mejor_idx_no]])
    print(f"     {ruta_str}")
    print(f"\n  💰 Costo total: {res_no[mejor_idx_no]:.4f}")

    # Graficar mejores soluciones
    print("\n\n" + "📊" * 35)
    print("  GENERANDO GRÁFICOS")
    print("📊" * 35)
    mostrar_ruta(rutas_tw[mejor_idx_tw], "Mejor_ruta_CON_ventanas")
    mostrar_ruta(rutas_no[mejor_idx_no], "Mejor_ruta_SIN_ventanas")

    fin_total = time.time()
    tiempo_total = fin_total - inicio_total

    print("\n\n" + "=" * 70)
    print(f"  ✅ EXPERIMENTOS COMPLETADOS")
    print(f"  ⏱️  Tiempo total de ejecución: {tiempo_total / 60:.2f} minutos ({tiempo_total:.1f}s)")
    print("=" * 70 + "\n")