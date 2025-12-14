from opt_classic.model import SPModel
import torch

print("Loading models...")
print("Note: This requires ~3-4GB of GPU memory")
print("Using model sharing to reduce memory footprint...")

model = SPModel.from_pretrained(
    base_model_path="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    draft_model_path="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    device_map="auto"
)
model.eval()

torch.cuda.empty_cache()
print("Models loaded successfully!")

your_message = "Hello, how are you?"

system_message = "You are a helpful assistant."
prompt = f"<|system|>\n{system_message}<|user|>\n{your_message}<|assistant|>\n"

print(f"\nInput prompt: {prompt}")
print("\nGenerating response...")

input_ids = model.tokenizer([prompt]).input_ids
input_ids = torch.as_tensor(input_ids).cuda()

output_ids = model.spgenerate(
    input_ids, 
    temperature=0, 
    max_new_tokens=64,
    nodes=20,
    threshold=0.7, 
    max_depth=6
)

output = model.tokenizer.decode(output_ids[0])

print("\n" + "="*80)
print("Output:")
print("="*80)
print(output)
print("="*80)

