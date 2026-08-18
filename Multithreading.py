import threading
import time

# 1. Función que simula una tarea que requiere tiempo de espera (I/O-bound)
def tarea(nombre, duracion):
    """Simula una tarea que toma un tiempo de ejecución (ej. una petición a un servidor)."""
    print(f"[{time.strftime('%H:%M:%S')}] Hilo {nombre}: Iniciando la tarea...")
    
    # Simulamos una espera de I/O (la CPU puede hacer otra cosa aquí)
    time.sleep(duracion) 
    
    print(f"[{time.strftime('%H:%M:%S')}] Hilo {nombre}: Tarea finalizada después de {duracion} segundos.")

# --- Ejecución Multithreading ---
def ejecutar_con_hilos(tareas):
    hilos = []
    
    print("\n--- Ejecución con Multithreading ---")
    inicio = time.time()

    # 1. Creación e inicio de los hilos
    for i, (nombre, duracion) in enumerate(tareas):
        # target: la función a ejecutar, args: los argumentos para esa función
        hilo = threading.Thread(target=tarea, args=(nombre, duracion))
        hilos.append(hilo)
        hilo.start() # Inicia la ejecución del hilo
        
    # 2. Esperar a que todos los hilos terminen
    for hilo in hilos:
        hilo.join() # Bloquea el programa principal hasta que el hilo haya terminado

    fin = time.time()
    print("\n¡Todos los hilos han terminado!")
    print(f"Tiempo total con hilos: {fin - inicio:.2f} segundos.")


# --- Ejecución Secuencial (Para Comparación) ---
def ejecutar_secuencialmente(tareas):
    print("\n--- Ejecución Secuencial (Sin Hilos) ---")
    inicio = time.time()
    
    for nombre, duracion in tareas:
        tarea(nombre, duracion) # Ejecuta la tarea directamente, esperando cada una.
        
    fin = time.time()
    print(f"\nTiempo total secuencial: {fin - inicio:.2f} segundos.")


if __name__ == "__main__":
    # Definición de tareas: (nombre, duración)
    lista_tareas = [
        ("A", 2),
        ("B", 3),
        ("C", 1)
    ]

    # Ejecución de la comparación
    ejecutar_secuencialmente(lista_tareas)
    
    ejecutar_con_hilos(lista_tareas)