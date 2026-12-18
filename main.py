import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
DATASET_NAME = "TIGER-Lab/MMLU-Pro"

print(f"Loading dataset {DATASET_NAME}...")
dataset = load_dataset(DATASET_NAME)
print(f"Dataset loaded.")

print(f"Loading model {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.padding_side = "left"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.bfloat16,
    device_map="auto",
)

model.eval()
print(f"Model loaded.")

sample = dataset["validation"][5]

options = "\n".join(
    f"{chr(65 + i)}. {option}"
    for i, option in enumerate(sample["options"])
)

prompt = f"""
Answer the following multiple-choice question.

{sample["question"]}

{options}

Output the letter of the correct answer (A, B, C, D, etc.) only. Do not include any other text in your response.
"""

print(f"Sending prompt to model:\n{prompt}")


messages = [{"role": "user", "content": prompt}]

inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
).to(model.device)

with torch.inference_mode():
    outputs = model(
        **inputs,
        output_hidden_states=True,
        use_cache=False,
        logits_to_keep=1,
    )

# Get next-token logits
logits = outputs.logits[0, -1, :].float()

# Get valid answer letters
letters = [chr(65 + i) for i in range(len(sample["options"]))]

# Convert letters to token IDs
token_ids = [
    tokenizer.encode(letter, add_special_tokens=False)
    for letter in letters
]

# Verify each letter corresponds to a single token
assert all(len(ids) == 1 for ids in token_ids)

token_ids = [ids[0] for ids in token_ids]

# Extract logits corresponding to valid answers
answer_logits = logits[token_ids]

# Convert logits to probabilities
probabilities = torch.softmax(answer_logits, dim=-1)

## ^^ these logits are softmax on only valid answers, not all possible outputs. So the probabilities are normalized over only the valid answers.


# Select most likely answer
prediction = letters[probabilities.argmax().item()]
correct = int(prediction == sample["answer"])

print("\nAnswer distribution:")

for letter, prob in zip(letters, probabilities):
    print(f"{letter}: {prob.item():7.2%}")

print(f"\nPrediction:   {prediction}")
print(f"Ground truth: {sample['answer']}")
print(f"Correct:      {correct}")
print(f"Confidence:   {probabilities.max().item():.2%}")