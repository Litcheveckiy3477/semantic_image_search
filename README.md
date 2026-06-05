# Visual Semantic Satellite Search

Educational project for semantic search over aerial and satellite scenes. The project starts from PatternNet, builds ResNet50-based visual embeddings, stores them in a local Qdrant collection, and evaluates retrieval quality with ranking metrics.

## Project Status

This repository is currently organized as a notebook-first learning project. The notebooks are empty placeholders for the planned workflow, while `src/` contains small reusable helper modules.

## Structure

```text
visual_semantic_satellite_search/
├── README.md
├── requirements.txt
├── config.yaml
├── notebooks/
│   ├── 01_eda_and_split.ipynb
│   ├── 02_baseline_imagenet.ipynb
│   ├── 03_finetune_resnet50.ipynb
│   ├── 04_embeddings_and_index.ipynb
│   ├── 05_evaluation.ipynb
│   └── 06_search_demo.ipynb
├── src/
│   ├── data.py
│   ├── metrics.py
│   └── retrieval.py
├── app/
│   └── streamlit_app.py
└── artifacts/
```

## Planned Workflow

1. Explore PatternNet and create reproducible train, validation, and test splits.
2. Measure a lower-bound baseline with frozen ImageNet ResNet50 features.
3. Fine-tune ResNet50 for remote sensing scene classification.
4. Extract embeddings and build a local Qdrant retrieval collection.
5. Evaluate retrieval with mAP@K, Recall@K, Precision@K, and t-SNE visualization.
6. Run a small notebook demo and later expose the same flow through Streamlit.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dataset Layout

```text
data/
└── PatternNet/
    ├── class_name_a/
    │   └── image_001.jpg
    └── class_name_b/
        └── image_001.jpg
```

## Artifacts

Generated models, metrics, embeddings, and Qdrant local storage should be written under `artifacts/`. This directory is ignored by git except for its placeholder file.

