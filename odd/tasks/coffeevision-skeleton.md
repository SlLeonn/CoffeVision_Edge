# CoffeeVision Edge — first repository version
Branch: `feat/coffeevision-skeleton` (unborn) · Delivery: `ask-on-risk`, local only · Checks: Python `unittest` · Forecast: ~400 authored lines excluding this logbook.

## Specs

- S1 — “Investiga, deja por escrito la especificación y el plan”; “Verifica el formato y layout del dataset, la partición oficial y los IDs de las etiquetas YOLO.” “Distingue lo que confirmaste en la documentación de lo que aún requiere una prueba en la Pi.”
- S2 — “Crea un README, un `.gitignore` y una configuración de ejemplo para el experimento.” “Añade una prueba pequeña con datos sintéticos que compruebe que una etiqueta YOLO vacía se acepta y que una etiqueta con un ID fuera del rango se rechaza.”
- S3 — “Prepara puntos de entrada claros para validar el dataset, entrenar, evaluar, exportar a ExecuTorch, predecir una foto y ejecutar el benchmark.” “Define un contrato común para Pi y Space: una imagen de entrada, cajas en coordenadas de la imagen original, clase y confianza. Una entrada válida puede devolver cero detecciones.”
- S4 — “Reserva el test para el reporte final y la demo, y ajusta los umbrales en validación. Incluye AP por clase y falsos positivos en imágenes sin cajas.” “Define el benchmark del mismo checkpoint en la misma Pi: mismo tamaño de entrada, lote de una imagen, configuración de hilos documentada y mediciones de latencia mediana y p95, pico de RAM y tamaño en disco.”

## Tasks

- T1 · S1/S4 · inline, source decisions and protocol · verified by primary sources and spec readback · no Git identity
- T2 · S2/S3 · inline, one dataset validator and its CLI tests · RED missing CLI → GREEN 2 tests · no Git identity
- T3 · S2/S3/S4 · inline, shared experiment and inference entry points · skeleton checks passed; real model/runtime proof pending · no Git identity

## Log

### L1 — Original request

Trabaja en la raíz del repositorio actual. Quiero dejar lista la primera versión del repo para un proyecto final de una materia llamada Procesamiento Digital de Imágenes del programa de pregrado ingenieria electronica. Aplica SDD dentro de tu flujo ODD. Investiga, deja por escrito la especificación y el plan, y después implementemos y verifiquemos el esqueleto en esta misma sesión.

## Contexto

El proyecto es un detector de plagas y enfermedades visibles en hojas de café. El usuario toma una foto con una cámara conectada a una Raspberry Pi 4 y recibe cajas con clase y confianza. La inferencia en la Pi será local y por fotografía. Por limitaciones recientes se descarta el uso de Hugging face.

Usaremos https://zenodo.org/records/22756170. La primera arquitectura candidata es YOLOv11 (Evalua cual yolov11 seria mejor para esta tarea y limitaciones que tenemos) preentrenado en COCO y ajustado por el grupo. El objetivo es entrenar en una GPU, exportar a ExecuTorch desde Linux y comparar PyTorch con ExecuTorch en la misma Raspberry Pi 4.

## Investigación y especificación

Consulta fuentes primarias y registra los enlaces y tus conclusiones en `docs/spec.md`. Empieza por estas fuentes:

- Dataset y auditoría oficial: https://doi.org/10.5281/zenodo.24691602
- README del dataset: https://zenodo.org/records/24691602/files/README.md
- Exportación con Ultralytics: https://docs.ultralytics.com/integrations/executorch/
- ExecuTorch en Raspberry Pi: https://docs.pytorch.org/executorch/stable/raspberry_pi_llama_tutorial.html

Verifica el formato y layout del dataset, la partición oficial y los IDs de las etiquetas YOLO. Documenta qué implica para la evaluación la auditoría de copias entre particiones y la procedencia de minador. Verifica también la compatibilidad del exportador con YOLOv11, la ruta de inferencia ARM64 y las opciones vigentes para el Space. Distingue lo que confirmaste en la documentación de lo que aún requiere una prueba en la Pi.

En `docs/spec.md`, deja la decisión inicial de arquitectura, entradas y salidas de inferencia, criterios de aceptación y un plan corto con este orden: prueba de exportación y carga en la Pi, entrenamiento y evaluación, luego integración con el Space. Usa un apartado breve para los resultados de la investigación.

## Esqueleto que debes implementar

- Crea un README, un `.gitignore` y una configuración de ejemplo para el experimento. Explica cómo preparar el entorno en Ubuntu/WSL, obtener el dataset y ejecutar los comandos disponibles.
- Prepara puntos de entrada claros para validar el dataset, entrenar, evaluar, exportar a ExecuTorch, predecir una foto y ejecutar el benchmark. Implementa primero las partes que puedas verificar con datos pequeños. Marca explícitamente los comandos que todavía dependan de entrenamiento, pesos o hardware.
- Define un contrato común para Pi y Space: una imagen de entrada, cajas en coordenadas de la imagen original, clase y confianza. Una entrada válida puede devolver cero detecciones. Prepara el punto de entrada de la demo y deja documentada la decisión de hosting.
- Deja escrito cómo se obtendrán las curvas de pérdida de entrenamiento y validación y cómo se calculará mAP50–95 en ambos conjuntos durante el entrenamiento. Reserva el test para el reporte final y la demo, y ajusta los umbrales en validación. Incluye AP por clase y falsos positivos en imágenes sin cajas.
- Define el benchmark del mismo checkpoint en la misma Pi: mismo tamaño de entrada, lote de una imagen, configuración de hilos documentada y mediciones de latencia mediana y p95, pico de RAM y tamaño en disco. Registra qué incluye cada medición.
- Añade una prueba pequeña con datos sintéticos que compruebe que una etiqueta YOLO vacía se acepta y que una etiqueta con un ID fuera del rango se rechaza. Ejecuta las comprobaciones locales del esqueleto y corrige los fallos reproducibles.

Mantén el repositorio sencillo. Usa dependencias verificadas y conserva el dataset, los pesos y los resultados de entrenamiento fuera de Git. En esta fase evita descargar el dataset completo, iniciar un entrenamiento largo, publicar el Space o hacer push. Deja cualquier métrica numérica pendiente hasta que exista una ejecución que la produzca.

Al terminar, resume qué implementaste, qué comandos ejecutaste, qué comprobaciones pasaron y cuál es la primera prueba física que falta en la Raspberry Pi.

### L2 — Baseline

Unborn `main`; created local feature branch. Existing `.atl/` is outside scope. No Git identity is configured, so work-unit commits cannot be attributed. Native review is globally off; unchanged.

### L3 — Spec and first check

Confirmed the v2.1.0 grouped release, audit limitations and the documented YOLO11/ExecuTorch host route. Chose FP32 YOLO11n and local-only demo in `docs/spec.md`. Dataset CLI tests failed before implementation and then both passed.

### L4 — Implementation and verification

Added the experiment CLI, example settings, pinned dependency profiles and local demo. PyPI metadata confirmed Python 3.12 artifacts for Linux x86-64 and aarch64 for each direct pin; no installation is claimed. Local tests exercised empty labels/detections, invalid class/boxes, original-image box serialization and latency summary. Independent verification reproduced a listed `.txt` being accepted as an image; added a failing regression first, then shared the supported image extensions between prediction and validation. The focused dataset tests and full suite (7 tests) passed, as did all eight help invocations. Independent recheck is pending. The dataset, weights, GPU experiment, Pi and demo runtime were not exercised.

### L5 — Independent recheck and remaining proof

Independent recheck: a listed `.txt` failed with exit 2 and the exact diagnostic; an uppercase `.PNG` with a blank label passed with exit 0 and one background image. Both fixtures remained byte-identical. No existing CLI baseline (unborn repository); Git commits remain blocked by missing identity. The next runtime check is the documented x86-64 COCO checkpoint export and paired `.pt`/`.pte` prediction on the Pi 4.
