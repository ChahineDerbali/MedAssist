import os
import yaml
from dataclasses import dataclass


@dataclass
class PathsConfig:
    data_root: str
    raw_pdf_dir: str
    interim_text_dir: str
    processed_dir: str
    doc_index_path: str


@dataclass
class AppConfig:
    paths: PathsConfig


def load_config(path: str = "configs/base.yml") -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    # Normalize paths to be relative to project root
    return AppConfig(
        paths=PathsConfig(
            data_root=os.path.normpath(paths["data_root"]),
            raw_pdf_dir=os.path.normpath(paths["raw_pdf_dir"]),
            interim_text_dir=os.path.normpath(paths["interim_text_dir"]),
            processed_dir=os.path.normpath(paths["processed_dir"]),
            doc_index_path=os.path.normpath(paths["doc_index_path"]),
        )
    )
