from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss

PDF_PATH = "./data_pdf/vw-id4-2020.pdf"
EMBEDDING_MODEL = "google/embeddinggemma-300m"


class FAISS_DATABASE:
    def __init__(
        self, pdf_path, vec_char_size: int = 500, vec_char_overlap_size: int = 50, k=3
    ):
        self.__pdf_path = pdf_path
        self.__vec_char_size = vec_char_size
        self.__vec_char_overlap_size = vec_char_overlap_size
        self.__k = k
        self.model = SentenceTransformer(EMBEDDING_MODEL)

        self.__pdfChunks, self.__fStore = self.__initiate()

    def __initiate(self):

        def text_from_pages():
            pdf = PdfReader(self.__pdf_path)
            pdfText = str()
            for page in pdf.pages:
                pdfText += page.extract_text()
            return pdfText

        def split_text():
            pdfText = text_from_pages()
            pdfChunks = list()
            beginPointer = 0
            while beginPointer < len(pdfText):
                endPointer = beginPointer + self.__vec_char_size
                pdfChunks.append(pdfText[beginPointer:endPointer])
                beginPointer = endPointer - self.__vec_char_overlap_size
            return pdfChunks

        def text_encoding():
            pdfChunks = split_text()
            encodedChunks = self.model.encode(pdfChunks)
            return pdfChunks, encodedChunks

        def faiss_store():
            pdfChunks, encodedChunks = text_encoding()
            store = faiss.IndexFlatL2(encodedChunks.shape[1])
            store.add(encodedChunks)
            return pdfChunks, store

        return faiss_store()

    def search(self, query: str):
        encodedQuery = self.model.encode([query])
        distance, indices = self.__fStore.search(encodedQuery, self.__k)
        result = [self.__pdfChunks[i] for i in indices[0]]

        return result


def Faiss_Search(query: str):
    """
    Retrieves the similarity search for "VW ID. 4"
    Args:
        query: user query whole or extracted. e.g. "how to turn off hill assist?" or "where is the switch for head light?"
    Returns:
        result: list of string from PDf in raw form.
    """

    result = fStore.search(query)
    return result


fStore = FAISS_DATABASE(pdf_path=PDF_PATH)


if __name__ == "__main__":
    while True:
        user = input("user> ")
        if user == "/bye":
            break
        else:
            ss = Faiss_Search(query=user)
            print(f"faiss> {ss}", len(ss))
