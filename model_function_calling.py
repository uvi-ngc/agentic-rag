from transformers import AutoProcessor, AutoModelForMultimodalLM, TextStreamer
from transformers.utils import get_json_schema
from helpers import Extract_Tool_Calls


MODEL_ID = "google/gemma-4-E4B-it"

model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID)
processor = AutoProcessor.from_pretrained(MODEL_ID)

# Prompt
chat = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "how's the weather in Tokyo in celsius?"},
]


def Get_Weather(location: str, unit: str = "celsius"):
    """
    Gets the current weather in a given location.

    Args:
        location: The city and country, e.g. "Berlin, Germany" or "Tokyo, Japan"
        unit: The unit to return the temperature in, default to "celsius". (choices: ["celsius", "fahrenheit"])

    Returns:
        temperature: The current temperature in the given location
        weather: The current weather in the given location
    """
    temperature = 15
    weather = "sunny"
    return (temperature, weather)


def Model_Call(chat: list) -> str:
    inputFormat = processor.apply_chat_template(
        chat,
        tools=[get_json_schema(Get_Weather)],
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
        else:
            chat.append({"role": "assistant", "content": bot})

        print(f"\nbot> {bot}\n")


# text = processor.apply_chat_template(
#     chat,
#     tools=[get_json_schema(Get_Weather)],
#     tokenize=False,
#     add_generation_prompt=True,
# )
# # streamer = TextStreamer(processor)
# inputs = processor(text=text, return_tensors="pt").to(model.device)
# out = model.generate(**inputs, max_new_tokens=128)
# generated_tokens = out[0][len(inputs["input_ids"][0]) :]
# output = processor.decode(generated_tokens, skip_special_tokens=False)

# calls = Extract_Tool_Calls(output)
# if calls:
#     results = [
#         {
#             "name": tc["name"],
#             "response": globals()[tc["name"]](**tc["arguments"]),
#         }
#         for tc in calls
#     ]
#     chat.append(
#         {
#             "role": "assistant",
#             "tool_calls": [{"function": call} for call in calls],
#             "tool_responses": results,
#         }
#     )

# text = processor.apply_chat_template(
#     chat,
#     tools=[get_json_schema(Get_Weather)],
#     tokenize=False,
#     add_generation_prompt=True,
# )
# # streamer = TextStreamer(processor)
# inputs = processor(text=text, return_tensors="pt").to(model.device)
# out = model.generate(**inputs, max_new_tokens=128)
# generated_tokens = out[0][len(inputs["input_ids"][0]) :]
# output = processor.decode(generated_tokens, skip_special_tokens=False)

# print(output)


# while True:
#     user = input("user> ")
#     if user == "/bye":
#         break
#     else:
#         chat.append()
