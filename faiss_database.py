from pathlib import Path
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
from multiprocessing import Manager, Pool, freeze_support
from itertools import repeat

PDF_PATH = list(Path("./car_manuals").glob("**/*.pdf"))
EMBEDDING_MODEL = "google/embeddinggemma-300m"
model = SentenceTransformer(EMBEDDING_MODEL)


class FAISS_DATABASE:
    def __init__(
        self, pdf_path, vec_char_size: int = 500, vec_char_overlap_size: int = 50, k=3
    ):
        self.__pdf_path = pdf_path
        self.__vec_char_size = vec_char_size
        self.__vec_char_overlap_size = vec_char_overlap_size
        self.__k = k
        self.model = model

        self.__pdfChunks, self.__fStore = self.__initiate()

    def __initiate(self):

        def text_from_pages():  # PAGES TO SINGLE STRING
            pdf = PdfReader(self.__pdf_path)
            pdfText = str()
            for page in pdf.pages:
                pdfText += page.extract_text()
            return pdfText

        def split_text():  # SPLIT ENTIRE PDF STRINGS
            pdfText = text_from_pages()
            pdfChunks = list()
            beginPointer = 0
            while beginPointer < len(pdfText):
                endPointer = beginPointer + self.__vec_char_size
                pdfChunks.append(pdfText[beginPointer:endPointer])
                beginPointer = endPointer - self.__vec_char_overlap_size
            return pdfChunks

        def text_encoding():  # ENCODE SPLIT STRINGS
            pdfChunks = split_text()
            encodedChunks = self.model.encode(pdfChunks)
            return pdfChunks, encodedChunks

        def faiss_store():
            pdfChunks, encodedChunks = text_encoding()
            store = faiss.IndexFlatL2(encodedChunks.shape[1])
            store.add(encodedChunks)
            return pdfChunks, store

        return faiss_store()

    def search(self, query: str) -> list:
        encodedQuery = self.model.encode([query])
        distance, indices = self.__fStore.search(encodedQuery, self.__k)
        result = [self.__pdfChunks[i] for i in indices[0]]

        return result


def Faiss_Call(pdfPath: str, managerDict: dict):
    managerDict[pdfPath.stem] = FAISS_DATABASE(pdf_path=pdfPath)


def Faiss_Init():
    manager = Manager()
    managerDict = manager.dict()

    with Pool() as p:
        p.starmap(
            func=Faiss_Call,
            iterable=zip(PDF_PATH, repeat(managerDict, len(PDF_PATH))),
        )
    p.join()
    return managerDict


fDict = Faiss_Init()


def Faiss_Search(car: str, search: str):

    result = fDict[car].search(search)
    return " ".join(result)


if __name__ == "__main__":
    freeze_support()
    fDict = Faiss_Init()

    while True:
        user = input("user> ")
        if user == "/bye":
            break
        else:
            ss = Faiss_Search(car="vw-id4-2020", search=user)
            print(f"faiss> {ss}")
