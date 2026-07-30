import os
import pickle
import random
import string
import time
from math import floor, trunc

import faiss
import torch
from dotenv import dotenv_values
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoProcessor

from logger_calls import logger_console_print

CONFIG = dotenv_values(".env")
DATABASE_PATH = CONFIG["DATABASE_PATH"]
EMBEDDING_MODEL = CONFIG["TEXT_EMBEDDING_MODEL"]
IMG_EMBEDDING_MODEL = CONFIG["TEXT_IMG_EMBEDDING_MODEL"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

text_model = SentenceTransformer(EMBEDDING_MODEL)
img_model = AutoModel.from_pretrained(IMG_EMBEDDING_MODEL)
img_processor = AutoProcessor.from_pretrained(IMG_EMBEDDING_MODEL)


def ID_GEN():
    letters = string.ascii_lowercase
    numbers = string.digits
    id = ""
    while len(id) < 9:
        LN = random.choice([letters, numbers])
        char = random.choice(LN)
        id += char
    return id


def Dir_Handle(images: tuple):
    os.makedirs("./.cache/images", exist_ok=True)
    imagesPath = []
    for index, image in enumerate(images):
        imgPath = f"./.cache/images/{ID_GEN()}{index}"
        try:
            image.save(imgPath, format="png")
        except OSError:
            image = image.convert("RGB")
            image.save(imgPath, format="jpeg")
        imagesPath.append(imgPath)
    return imagesPath


def Time_Measure(func):
    def wrapper(*args, **kwargs):
        sTime = time.time()
        result = func(*args, **kwargs)
        eTime = trunc(time.time() - sTime)
        minutes = floor(eTime / 60)
        seconds = eTime % 60
        if func.__name__ == "Faiss_Init":
            msg = "Embedding"
        elif func.__name__ == "Image_Init":
            msg = "Image Idexing"

        logger_console_print(
            f"[INFO] {msg} took {minutes}m{(' ' + str(seconds) + 's') if seconds else ''}."
        )
        return result

    return wrapper


def Manual_Path(car_id: str):
    return car_id.replace("_", "/")


def Faiss_Text_Search(car: str, search: str):
    logger_console_print("Faiss_Text_Search")

    def Faiss_Search(store, pkl, query, knn=3):
        store = faiss.read_index(store)
        _d, s_idx = store.search(text_model.encode([query]), knn)
        result = []
        with open(pkl, "rb") as f:
            data = pickle.load(f)
        for idx in s_idx[0]:
            result.append(data[idx])
        return " ".join(result)

    manual_path = Manual_Path(car)
    index_file = f"{DATABASE_PATH}/{manual_path}/text.index"
    pickle_file = f"{DATABASE_PATH}/{manual_path}/text.pkl"
    return Faiss_Search(index_file, pickle_file, search)


def Faiss_Img_Search(car: str, search: str):
    def Faiss_Search(store, pkl, query, knn=2):
        inputs = img_processor(text=query, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            features = img_model.get_text_features(**inputs).pooler_output
        features = (
            torch.nn.functional.normalize(features, dim=-1)
            # (features / features.norm(dim=-1, keepdim=True))
            .cpu()
            .numpy()
            .astype("float32")
        )
        store = faiss.read_index(store)
        _d, s_idx = store.search(features, knn)
        result = []
        with open(pkl, "rb") as f:
            data = pickle.load(f)
        for idx in s_idx[0]:
            result.append(data[idx])
        return result

    manual_path = Manual_Path(car)
    index_file = f"{DATABASE_PATH}/{manual_path}/img.index"
    pickle_file = f"{DATABASE_PATH}/{manual_path}/img.pkl"

    return Faiss_Search(index_file, pickle_file, search)


if __name__ == "__main__":
    print(Faiss_Text_Search("vw_id4_2020", "outerbody overview"))
    print(Faiss_Img_Search("vw_id4_2020", "outerbody overview"))
