from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw
import streamlit as st

from utils.paths import DATA

CLASSES = ["roya", "coco", "minador"]
COLORS = ["#e7a13d", "#388bd1", "#cb73a6"]


def app():
    st.title("Dataset · CoffeeLeaf-CO v2.1.0")
    st.caption("Distribución oficial documentada (no inventario local)")
    st.bar_chart(
        pd.DataFrame({"Partición": ["Train", "Val", "Test"], "Imágenes": [1577, 382, 356]}).set_index("Partición"),
        color="#527C49",
    )
    st.table(pd.DataFrame({"ID": [0, 1, 2], "Clase": CLASSES, "Descripción": ["Roya", "Daño atribuido a coco", "Minador"]}))
    st.warning(
        "Auditoría: 49 de 356 imágenes de test señaladas por copias transformadas entre particiones "
        "(excluirlas es una prueba de sensibilidad, no una evaluación independiente). "
        "Además, `minador` proviene exclusivamente de datos de laboratorio brasileños y todas sus imágenes de test "
        "pertenecen a una componente conectada de 272 imágenes repartida entre train/val/test, por lo que no establece "
        "rendimiento independiente en campo colombiano."
    )
    st.subheader("Explorador local de anotaciones")
    root = Path(st.text_input("Raíz del dataset", str(DATA))).expanduser()
    split = st.selectbox("Partición", ["train", "val", "test"])
    if not (root / f"{split}.txt").is_file():
        st.info("Extrae el dataset oficial para activar esta sección.")
        return
    try:
        from coffeevision import label_path, split_images

        paths = list(split_images(root, split))
        counts = [0, 0, 0]
        empty = missing = invalid = 0
        for p in paths:
            q = label_path(p)
            if not q.is_file():
                missing += 1
                continue
            lines = [row.strip() for row in q.read_text().splitlines() if row.strip()]
            empty += not lines
            for row in lines:
                try:
                    cls, x, y, w, h = row.split()
                    cls = int(cls)
                    x, y, w, h = map(float, (x, y, w, h))
                    if cls not in range(3) or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                        raise ValueError()
                    counts[cls] += 1
                except ValueError:
                    invalid += 1
        st.bar_chart(pd.DataFrame({"Clase": CLASSES, "Anotaciones": counts}).set_index("Clase"), color="#A27845")
        a, b, c = st.columns(3)
        a.metric("Imágenes", len(paths))
        b.metric("Etiquetas vacías", empty)
        c.metric("Etiquetas faltantes", missing)
        if invalid:
            st.warning(f"Filas inválidas: {invalid}")
        i = st.number_input("Índice de imagen", 0, len(paths) - 1, 0)
        p = paths[int(i)]
        im = Image.open(p).convert("RGB")
        ann = im.copy()
        draw = ImageDraw.Draw(ann)
        W, H = im.size
        q = label_path(p)
        if q.is_file():
            for row in q.read_text().splitlines():
                try:
                    cls, x, y, w, h = row.split()
                    cls = int(cls)
                    x, y, w, h = map(float, (x, y, w, h))
                    if cls not in range(3) or w <= 0 or h <= 0:
                        continue
                    box = [
                        max(0, min(W, (x - w / 2) * W)),
                        max(0, min(H, (y - h / 2) * H)),
                        max(0, min(W, (x + w / 2) * W)),
                        max(0, min(H, (y + h / 2) * H)),
                    ]
                    draw.rectangle(box, outline=COLORS[cls], width=3)
                    draw.text(box[:2], CLASSES[cls], fill=COLORS[cls])
                except (ValueError, OverflowError):
                    continue
        a, b = st.columns(2)
        a.image(im, caption=p.name, width="stretch")
        b.image(ann, caption="Anotación de referencia (no predicción)", width="stretch")
        if st.button("Validar dataset completo"):
            from coffeevision import validate_dataset

            st.json(validate_dataset(root))
    except Exception as exc:
        st.error(f"No se pudo leer el dataset: {exc}")
