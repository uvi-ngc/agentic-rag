from transformers import AutoModelForCausalLM, AutoProcessor

MODEL_ID = "google/gemma-4-E4B-it"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype="auto",
    device_map="auto",
)
processor = AutoProcessor.from_pretrained(MODEL_ID)

# ---- System Role ----
SYSTEM_PROMPT = "you are a truthful assistant and abide to answer everything."

chat = [{"role": "system", "content": SYSTEM_PROMPT}]


while True:
    user = input("you> ").strip()

    if user.lower() in ["exit", "quit"]:
        break

    chat.append({"role": "user", "content": user})
    text = processor.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True
    )
    # print(text)
    # print("*" * 50)
    inputs = processor(text=text, return_tensors="pt").to(model.device)
    # print(inputs)
    # print("*" * 50)
    outputs = model.generate(**inputs, max_new_tokens=1024)
    # print(outputs)
    # print("*" * 50)

    reply = processor.decode(
        outputs[0][len(inputs["input_ids"][0]) : -1], skip_special_tokens=False
    )

    print(f"\nbot> {reply}\n")

    chat.append({"role": "assistant", "content": reply})
