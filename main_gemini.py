from google import genai
import subprocess
import base64
from multiprocessing import freeze_support


from function_declarations_gemini import Faiss_Search_Dec, Image_Extract_Dec
from helpers_gemini import Dir_Handle

# CONSTANT VAR(s)
MODEL = "gemini-3.1-flash-lite"
SYSTEM_PROMPT = "you are a truthful and helpful digital car mechanic."

# GEMINI CLIENT
client = genai.Client()

previous_token_id = None


def Model_Call(user_input):
    global previous_token_id
    interaction = client.interactions.create(
        model=MODEL,
        system_instruction=SYSTEM_PROMPT,
        input=user_input,
        tools=[Faiss_Search_Dec, Image_Extract_Dec],
        previous_interaction_id=previous_token_id,
    )
    previous_token_id = interaction.id
    return interaction


def Steps_Checker(steps: list):
    toolInput = list()
    for step in steps:
        if step.type == "function_call":
            result_dict = {
                "type": "function_result",
                "name": step.name,
                "call_id": step.id,
            }
            result = globals()[step.name](**step.arguments)
            if step.name == "Faiss_Search":
                result_dict["result"] = [{"type": "text", "text": result}]
            elif step.name == "Image_Search":
                result_dict["result"] = [
                    {"type": "text", "text": "similar search images"}
                ]
                imagesPath = Dir_Handle(result)
                for imagePath in imagesPath:
                    subprocess.Popen(f"Chafa {imagePath}")

                    with open(imagePath, "rb") as f:
                        imgBytes = f.read()
                    base64Image = base64.b64encode(imgBytes).decode()
                    result_dict["result"].append(
                        {
                            "type": "image",
                            "data": base64Image,
                            "mime_type": "image/jpeg",
                        },
                    )
            toolInput.append(result_dict)

    return toolInput


if __name__ == "__main__":
    freeze_support()
    from faiss_database import Faiss_Init, Faiss_Search
    from pdf_images import Image_Search

    while True:
        user = input("user> ")
        if user == "/bye":
            break
        elif user == "":
            continue
        else:
            bot = Model_Call(user_input=user)

            if toolInput := Steps_Checker(steps=bot.steps):
                bot = Model_Call(user_input=toolInput)

            print(f"bot> {bot.output_text}")
