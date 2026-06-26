from pathlib import Path
from pypdf import PdfReader
from multiprocessing import Manager, Pool, freeze_support
from itertools import repeat

# GEMINI CLIENT

PDF_PATH = list(Path("./car_manuals").glob("**/*.pdf"))


def Image_Index(pdf_path) -> None:
    i_count = 0
    i_dict = dict()
    pdf = PdfReader(pdf_path)
    for page in pdf.pages:
        for img in page.images:
            i_dict[i_count] = (img.name, img.image)
            i_count += 1

    return i_dict


def Image_Call(pdfPath: str, managerDict: dict):
    managerDict[pdfPath.stem] = Image_Index(pdf_path=pdfPath)


def Image_Init() -> dict:
    manager = Manager()
    managerDict = manager.dict()

    with Pool() as p:
        p.starmap(
            func=Image_Call,
            iterable=zip(PDF_PATH, repeat(managerDict, len(PDF_PATH))),
        )
    p.join()
    return managerDict


iDict = Image_Init()


def Image_Search(car: str, indexes: tuple | list) -> None:
    iList = list()
    for i in set(indexes):
        iList.append(iDict[car][i])
    return iList


if __name__ == "__main__":
    freeze_support()
    iDict = Image_Init()

    while True:
        user = input("user> ")
        if user == "/bye":
            break
        else:
            Image_Search(car="vw-id4-2020", indexes=[user])
