import base64
import subprocess

from dotenv import dotenv_values
from google import genai

from function_declarations import Faiss_Image_Search_Dec, Faiss_Text_Search_Dec
from helpers import Dir_Handle, Faiss_Img_Search, Faiss_Text_Search
from logger_calls import Log_Console, logger_console_print

# ENV
CONFIG = dotenv_values(".env")
SECRETS = dotenv_values(".env_secrets")
# CONSTANT VAR(s)
MODEL = CONFIG["LLM"]
SYSTEM_PROMPT = "you are a truthful and helpful digital car mechanic."


def Model_Call(user_input):
    global previous_token_id
    interaction = client.interactions.create(
        model=MODEL,
        system_instruction=SYSTEM_PROMPT,
        input=user_input,
        tools=[Faiss_Text_Search_Dec, Faiss_Image_Search_Dec],
        previous_interaction_id=previous_token_id,
    )
    previous_token_id = interaction.id
    logger_console_print(f"[MODEL] {interaction.steps}")
    if toolInput := Steps_Checker(steps=interaction.steps):
        interaction = Model_Call(user_input=toolInput)
    return interaction


def Steps_Checker(steps: list):
    toolInput = []
    for step in steps:
        if step.type == "function_call":
            result_dict = {
                "type": "function_result",
                "name": step.name,
                "call_id": step.id,
            }
            result = globals()[step.name](**step.arguments)
            if step.name == "Faiss_Text_Search":
                result_dict["result"] = [{"type": "text", "text": result}]
            elif step.name == "Faiss_Img_Search":
                result_dict["result"] = [
                    {"type": "text", "text": "similar search images"}
                ]
                imagesPath = Dir_Handle(result)
                for imagePath in imagesPath:
                    chafa = subprocess.Popen(f"Chafa {imagePath}")
                    chafa.wait()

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
    Log_Console()
    logger_console_print(f"[INFO] {MODEL} LLM is running...")
    client = genai.Client(api_key=SECRETS["GEMINI_API_KEY"])
    previous_token_id = None

    while True:
        user = input("user> ")
        if user == "/bye":
            break
        elif user.strip(" ") == "":
            continue
        else:
            bot = Model_Call(user_input=user)
            print(f"bot> {bot.output_text}")
