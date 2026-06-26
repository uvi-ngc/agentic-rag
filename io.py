from google import genai

from function_declarations_gemini import Faiss_Search_Dec
from faiss_database import Faiss_Search

# CONSTANT VAR(s)
MODEL = "gemini-3.1-flash-lite"
SYSTEM_PROMPT = "you are a truthful and helpful digital car mechanic."

client = genai.Client()


# user_input = "how to adjust steering wheel?"
previous_id = None

while True:
    user_input = input("user> ")
    interaction = client.interactions.create(
        model=MODEL,
        input=user_input,
        tools=[Faiss_Search_Dec],
        previous_interaction_id=previous_id,
    )

    function_results = []
    for step in interaction.steps:
        if step.type == "function_call":
            result = globals()[step.name](**step.arguments)
            # print(f"Called {step.name}({step.arguments}) → {result}")
            function_results.append(
                {
                    "type": "function_result",
                    "name": step.name,
                    "call_id": step.id,
                    "result": [{"type": "text", "text": result}],
                }
            )

    if not function_results:
        break

    user_input = function_results
    previous_id = interaction.id

print(interaction.output_text)
