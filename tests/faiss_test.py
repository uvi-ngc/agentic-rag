import pickle  # noqa: I001
from multiprocessing import Pool
from pathlib import Path
import subprocess

import faiss
import torch
from dotenv import dotenv_values
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoProcessor

import context
from helpers import Dir_Handle

CONFIG = dotenv_values(".env")
DATABASE_PATH = CONFIG["DATABASE_PATH"]
EMBEDDING_MODEL = CONFIG["TEXT_EMBEDDING_MODEL"]
IMG_EMBEDDING_MODEL = CONFIG["TEXT_IMG_EMBEDDING_MODEL"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# text_model = SentenceTransformer(EMBEDDING_MODEL)
# img_model = AutoModel.from_pretrained(IMG_EMBEDDING_MODEL)
# img_processor = AutoProcessor.from_pretrained(IMG_EMBEDDING_MODEL)

img_pickle = next(iter(Path(DATABASE_PATH).glob("audi/**/img.pkl")))

with open(img_pickle, "rb") as ip:
    data = pickle.load(ip)

img_cache = Dir_Handle(data[20:24])
for imagePath in img_cache:
    chafa = subprocess.Popen(f"Chafa {imagePath}")
    chafa.wait()


if __name__ == "__main__":
    pass
    # print(img_pickle)
