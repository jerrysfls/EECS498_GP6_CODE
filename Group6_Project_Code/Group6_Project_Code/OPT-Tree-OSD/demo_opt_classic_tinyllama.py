from opt_classic.model import SPModel
import torch

print("Loading models...")
model = SPModel.from_pretrained(
    base_model_path="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    draft_model_path="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    device_map="auto"
)
model.eval()
print("Models loaded successfully!")

your_message = "Hello, how are you?"

system_message = "You are a helpful assistant."
prompt = f"<|system|>\n{system_message}<|user|>\n{your_message}<|assistant|>\n"

print(f"\nInput prompt: {prompt}")
print("\nGenerating response...")

input_ids = model.tokenizer([prompt]).input_ids
input_ids = torch.as_tensor(input_ids).cuda()
output_ids = model.spgenerate(input_ids, temperature=0, max_new_tokens=128, nodes=30, threshold=0.7, max_depth=8)

full_output = model.tokenizer.decode(output_ids[0])

if "<|assistant|>" in full_output:
    parts = full_output.split("<|assistant|>")
    if len(parts) > 1:
        first_response = parts[1].split("<|")[0] if "<|" in parts[1] else parts[1]
        output = prompt + first_response.strip()
    else:
        output = full_output
else:
    output = full_output

print("\n" + "="*80)
print("Output:")
print("="*80)
print(output)
print("="*80)

