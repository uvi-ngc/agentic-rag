import os
from PIL import Image
import string
import random


def ID_GEN():
    letters = string.ascii_lowercase
    numbers = string.digits
    id = str()
    while len(id) < 9:
        LN = random.choice([letters, numbers])
        char = random.choice(LN)
        id += char
    return id


def Dir_Handle(images: tuple):
    os.makedirs("./.cache/images", exist_ok=True)
    imagesPath = list()
    for image in images:
        imgPath = f"./.cache/images/{ID_GEN()}{os.path.splitext(image[0])[-1]}"
        image[1].save(imgPath)
        imagesPath.append(imgPath)
    return imagesPath


if __name__ == "__main__":
    img = Image.open(r"C:\Users\utsav.vithani\Desktop\code\py\IO\bull.png")
    print(Dir_Handle([("Im0.jp2", img)]))
