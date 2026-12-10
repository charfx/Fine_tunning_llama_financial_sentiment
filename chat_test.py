from unsloth import FastLanguageModel

MODEL_DIR = "./models/llama-3.2-3b-instruct-4bit"

# Chargement du modèle local en 4-bit sur le GPU
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_DIR,
    max_seq_length=2048,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)  # mode génération (plus rapide)

print("Modèle chargé. Tape ta question ('exit' pour quitter).")
while True:
    question = input("\nToi : ")
    if question.strip().lower() == "exit":
        break

    messages = [{"role": "user", "content": question}]
    # Le chat template transforme la conversation au format attendu par Llama Instruct
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to("cuda")

    output = model.generate(input_ids=inputs, max_new_tokens=256, temperature=0.7, do_sample=True)
    reponse = tokenizer.decode(output[0][inputs.shape[1]:], skip_special_tokens=True)
    print("Llama :", reponse)