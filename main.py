from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
)
from transformers.utils import get_json_schema

from database_faiss import Faiss_Search
from pdf_io import Image_Extract
from helpers import Extract_Tool_Calls, Regex_Fig

MODEL_ID = "google/gemma-4-E4B-it"

model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID)
processor = AutoProcessor.from_pretrained(MODEL_ID)

# ---- System Role ----
SYSTEM_PROMPT = "you are a truthful and helpful digital mechanic."

chat = [{"role": "system", "content": SYSTEM_PROMPT}]


def Model_Call(chat: list) -> str:
    inputFormat = processor.apply_chat_template(
        chat,
        tools=[get_json_schema(Faiss_Search)],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputEncode = processor(text=inputFormat, return_tensors="pt").to(model.device)
    modelInferTotal = model.generate(**inputEncode, max_new_tokens=1024)
    modelInferExtract = modelInferTotal[0][len(inputEncode["input_ids"][0]) : -1]
    modelDecode = processor.decode(modelInferExtract, skip_special_tokens=False)

    return modelDecode


def Chat_Construct(tool_construct: list, chat: list):
    if tool_construct:
        results = [
            {
                "name": tc["name"],
                "response": globals()[tc["name"]](**tc["arguments"]),
            }
            for tc in tool_construct
        ]
        chat.append(
            {
                "role": "assistant",
                "tool_calls": [{"function": call} for call in tool_construct],
                "tool_responses": results,
            }
        )


def Image_Display(model_resp: str):
    indexes = Regex_Fig(model_resp)
    if indexes:
        images = Image_Extract(indexes)
        for image in images:
            image.show()


while True:
    user = input("user> ")
    if user == "/bye":
        break
    else:
        chat.append({"role": "user", "content": user})
        bot = Model_Call(chat)
        toolConstruct = Extract_Tool_Calls(bot)
        if toolConstruct:
            Chat_Construct(toolConstruct, chat)
            bot = Model_Call(chat)
            Image_Display(bot)

        else:
            chat.append({"role": "assistant", "content": bot})

        print(f"\nbot> {bot}\n")
