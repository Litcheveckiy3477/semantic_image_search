from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from qdrant_client import QdrantClient

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data import get_transforms, load_config  # noqa: E402
from encoders import encode_image, load_encoder  # noqa: E402

st.set_page_config(page_title="Visual Semantic Satellite Search", layout="wide")

config = load_config(ROOT / "config.yaml")
MODELS_CFG = config["models"]
MODEL_KEYS = list(MODELS_CFG)
DATA_ROOT = ROOT / config["paths"]["data_root"]
QDRANT_DIR = ROOT / config["paths"]["qdrant_storage"]
IMAGE_SIZE = int(config["data"]["image_size"])
DEFAULT_TOP_K = int(config["retrieval"]["top_k"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Embedded Qdrant allows one client per storage path per process, so the client,
# encoders, and transform are cached across Streamlit reruns.


@st.cache_resource
def get_client() -> QdrantClient:
    return QdrantClient(path=str(QDRANT_DIR))


@st.cache_resource
def get_encoder(model_key: str):
    return load_encoder(model_key, config, DEVICE, ROOT)


@st.cache_resource
def get_transform():
    return get_transforms(image_size=IMAGE_SIZE, augment=False)


def run_search(image: Image.Image, model_key: str, top_k: int):
    vector = encode_image(get_encoder(model_key), image, get_transform(), DEVICE)
    collection = MODELS_CFG[model_key]["collection"]
    points = get_client().query_points(
        collection_name=collection, query=vector.tolist(), limit=top_k, with_payload=True
    ).points
    return [(float(p.score), dict(p.payload or {})) for p in points]


def check_readiness(model_key: str) -> bool:
    if not QDRANT_DIR.exists():
        st.error("Qdrant storage not found - run notebook 05 first.")
        return False
    ok = True
    checkpoint = MODELS_CFG[model_key].get("checkpoint")
    if checkpoint is not None and not (ROOT / checkpoint).exists():
        st.error(f"Checkpoint missing: {checkpoint} - run the training notebook.")
        ok = False
    try:
        count = get_client().count(MODELS_CFG[model_key]["collection"]).count
        st.success(f"Collection '{MODELS_CFG[model_key]['collection']}' ready - {count} indexed images.")
    except Exception as error:  # noqa: BLE001 - surface any Qdrant/lock error to the UI
        st.error(f"Collection not ready: {error}")
        ok = False
    return ok


st.title("Visual Semantic Satellite Search")
st.caption("Query-by-image retrieval over PatternNet: CNN embeddings + Qdrant nearest-neighbour search.")

with st.sidebar:
    default_idx = MODEL_KEYS.index("metric") if "metric" in MODEL_KEYS else 0
    model_key = st.selectbox("Model", MODEL_KEYS, index=default_idx)
    top_k = st.slider("Top K", min_value=1, max_value=30, value=DEFAULT_TOP_K)
    st.caption(f"Embedding dim: {MODELS_CFG[model_key]['dim']}")
    st.caption(f"Collection: {MODELS_CFG[model_key]['collection']}")
    st.caption(f"Compute device: {DEVICE.type}")

ready = check_readiness(model_key)

uploaded_file = st.file_uploader(
    "Upload a query image", type=["jpg", "jpeg", "png", "tif", "tiff", "bmp", "webp"]
)

if uploaded_file is None:
    st.info("Upload a satellite or aerial image to search the gallery.")
elif not ready:
    st.warning("Fix the readiness issues above before searching.")
else:
    query_image = Image.open(uploaded_file).convert("RGB")
    query_col, results_col = st.columns([1, 3])
    with query_col:
        st.image(query_image, caption="Query image", use_container_width=True)

    with st.spinner(f"Encoding with the '{model_key}' model and searching..."):
        results = run_search(query_image, model_key, top_k)

    with results_col:
        st.markdown(f"**Top {len(results)} - {model_key} model ({MODELS_CFG[model_key]['dim']}-d)**")
        per_row = 5
        for start in range(0, len(results), per_row):
            cols = st.columns(per_row)
            for col, (score, payload) in zip(cols, results[start:start + per_row]):
                image_path = DATA_ROOT / str(payload.get("relative_path", ""))
                with col:
                    if image_path.exists():
                        st.image(str(image_path), use_container_width=True)
                    st.caption(f"{payload.get('class_name', '?')}  -  {score:.3f}")
