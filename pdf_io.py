from pypdf import PdfReader

PDF_PATH = r".\data_pdf\vw-id4-2020.pdf"


def Image_Index() -> None:
    i_count = 0
    i_dict = dict()
    pdf = PdfReader(PDF_PATH)  # pypdf
    for page in pdf.pages:
        for _, img in enumerate(page.images):
            i_dict[i_count] = img
            i_count += 1

    return i_dict


I_DICT = Image_Index()


def Image_Extract(indexes: list):
    """
    Retrieves image from figure number.
    Args:
        indexes: list of integers
    Returns:
        list of PIL images
    """
    result = list()
    for i in indexes:
        try:
            result.append(I_DICT[i].image)
        except KeyError:
            continue
    return result


if __name__ == "__main__":
    pass
