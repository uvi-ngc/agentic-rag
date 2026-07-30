import pickle  # noqa: I001
from multiprocessing import Pool
from pathlib import Path
from typing import Literal

import faiss
import numpy as np
import torch
from dotenv import dotenv_values
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoProcessor


CONFIG = dotenv_values(".env")
PDF_PATH = list(Path(CONFIG["MANUAL_PATH"]).glob("**/*.pdf"))
DATABASE_PATH = CONFIG["DATABASE_PATH"]
EMBEDDING_MODEL = CONFIG["TEXT_EMBEDDING_MODEL"]
IMG_EMBEDDING_MODEL = CONFIG["TEXT_IMG_EMBEDDING_MODEL"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

type Mode = Literal["text", "img"]


class DATABASE:
    def __init__(
        self,
        # model,
        pdf_path,
        vec_char_size: int = 500,
        vec_char_overlap_size: int = 50,
        k=3,
    ):
        self.pdf_path = pdf_path
        self.vec_char_size = vec_char_size
        self.vec_char_overlap_size = vec_char_overlap_size
        self.k = k

        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.img_model = AutoModel.from_pretrained(IMG_EMBEDDING_MODEL)
        self.img_processor = AutoProcessor.from_pretrained(IMG_EMBEDDING_MODEL)
        self.img_model.to(DEVICE)

        self.common_path_to_save = self.common_path()
        self.initiate()

    def initiate(self):

        def text_img_from_pages():  # PAGES TO SINGLE STRING
            pdf = PdfReader(self.pdf_path)
            pdfText = ""
            pdfImages = []
            for page in pdf.pages:
                pdfText += page.extract_text()
                for img in page.images:
                    pdfImages.append(img.image)
            return pdfText, pdfImages

        def split_text(pdf_text):  # SPLIT ENTIRE PDF STRINGS
            pdfChunks = []
            beginPointer = 0
            while beginPointer < len(pdf_text):
                endPointer = beginPointer + self.vec_char_size
                pdfChunks.append(pdf_text[beginPointer:endPointer])
                beginPointer = endPointer - self.vec_char_overlap_size
            return pdfChunks

        def text_encoding(pdf_chunks):  # ENCODE SPLIT STRINGS
            encodedChunks = self.model.encode(pdf_chunks)
            store = faiss.IndexFlatL2(encodedChunks.shape[1])
            store.add(encodedChunks)
            return store

        def img_encoding(imgs):
            img_encodings = []
            for img in imgs:
                img = img.convert("RGB")
                inputs = self.img_processor(images=img, return_tensors="pt").to(DEVICE)
                with torch.no_grad():
                    features = self.img_model.get_image_features(**inputs).pooler_output
                features = (
                    torch.nn.functional.normalize(features, dim=-1)
                    # (features / features.norm(dim=-1, keepdim=True))
                    .cpu()
                    .numpy()
                    .astype("float32")
                )
                img_encodings.append(features)
            img_encodings = np.vstack(img_encodings)
            dim = img_encodings.shape[1]
            store = faiss.IndexFlatIP(dim)
            store.add(img_encodings)
            return store

        def text_img_encodings():
            pdfText, pdfImages = text_img_from_pages()
            pdfChunks = split_text(pdfText)
            t_store = text_encoding(pdfChunks)
            i_store = img_encoding(pdfImages)

            return pdfChunks, t_store, pdfImages, i_store

        def pkl_store(data, mode: Mode):
            file = f"{DATABASE_PATH}/{self.common_path_to_save}/{mode}.pkl"
            Path(file).parent.mkdir(parents=True, exist_ok=True)
            with open(file, "wb") as f:
                pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)

        def faiss_store(faiss_store, mode: Mode):
            file = f"{DATABASE_PATH}/{self.common_path_to_save}/{mode}.index"
            Path(file).parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(faiss_store, file)

        def db_save():

            pdfChunks, t_store, pdfImages, i_store = text_img_encodings()
            pkl_store(pdfChunks, mode="text")
            pkl_store(pdfImages, mode="img")
            faiss_store(t_store, mode="text")
            faiss_store(i_store, mode="img")

        db_save()

    def common_path(self):
        year = self.pdf_path.stem
        model = self.pdf_path.parent
        oem = model.parent.name
        return f"{oem}/{model.name}/{year}"


def Skip_Indexed():
    non_indexed_pdf_paths = []
    for pdf_path in PDF_PATH:
        parts = pdf_path.parts
        pattern = "/".join(parts[1:]).split(".")[0]
        if not Path(DATABASE_PATH).joinpath(pattern).exists():
            non_indexed_pdf_paths.append(pdf_path)
    return non_indexed_pdf_paths


def Faiss_Init(reindex=False):
    logger_console_print("[TASK] Embedding PDF Manuals...")
    if not reindex:
        pdx_paths = Skip_Indexed()
    else:
        pdx_paths = PDF_PATH
    logger_console_print(f"[TASK] Embedding PDFs {pdx_paths}")

    with Pool(len(pdx_paths)) as p:
        p.map(func=DATABASE, iterable=pdx_paths)


if __name__ == "__main__":
    import context  # noqa: F401

    from helpers import Time_Measure
    from logger_calls import Log_Console, logger_console_print

    Log_Console()
    logger_console_print("[INFO] Starting PDX text & images vector indexing...")
    Time_Measure(Faiss_Init)(reindex=False)
