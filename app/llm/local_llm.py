from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("Loading TinyLlama model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32
)

model.eval()

print("TinyLlama loaded successfully")


def generate_response(prompt: str):

    # tokenize safely
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    )

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
            temperature=0.2,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )

    # only decode generated tokens (avoid prompt repetition)
    generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

    decoded = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return decoded.strip()