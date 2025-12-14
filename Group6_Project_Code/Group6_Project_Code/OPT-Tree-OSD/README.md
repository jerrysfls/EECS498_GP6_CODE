# OPT-Tree with Online Speculative Decoding (OSD)

OPT-Tree is an adaptive and scalable speculative decoding framework that supports any autoregressive draft model. Combined with Online Speculative Decoding (OSD) training mechanism, it can optimize the draft model online during generation to improve acceptance rate.

## Core Features

- **OPT-Tree Framework**: Supports generating multiple tokens (>10) in a single decoding step
- **Online Speculative Decoding (OSD)**: Online training of the draft model during generation to learn the target model's distribution
- **Adaptive Tree Structure**: Dynamically adjusts tree structure based on probability threshold
- **KV Cache Optimization**: Efficient KV cache management supporting multi-node parallel inference

## Project Structure

```
OPT-Tree/
├── opt_classic/          # Core framework code
│   ├── model.py         # SPModel class integrating OPT-Tree and OSD
│   ├── osd_trainer.py   # OSD trainer managing online training
│   ├── tree.py          # Tree structure implementation
│   ├── utils.py         # Utility functions (verify, tree_decoding, etc.)
│   ├── kv_cache.py      # KV cache management
│   ├── modeling_llama_kv.py  # Llama model KV implementation
│   └── configs.py        # Configuration class
├── demo_opt_classic.py  # Basic demo script
├── demo_opt_classic_tinyllama.py  # TinyLlama demo (full version)
├── demo_opt_classic_tinyllama_lite.py  # TinyLlama demo (lightweight version)
├── demo_opt_classic_with_osd.py  # OSD demo
└── requirements.txt     # Dependencies
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Basic Usage (without OSD)

```python
from opt_classic.model import SPModel
import torch

model = SPModel.from_pretrained(
    base_model_path="meta-llama/Llama-2-7b-chat-hf",
    draft_model_path="JackFram/llama-68m",
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    device_map="auto"
)
model.eval()

input_ids = torch.as_tensor([[1, 2, 3]]).cuda()
output_ids = model.spgenerate(
    input_ids,
    temperature=0,
    max_new_tokens=1024,
    nodes=50,
    threshold=0.7,
    max_depth=10
)
```

### Enable OSD Training

```python
model = SPModel.from_pretrained(
    base_model_path="meta-llama/Llama-2-7b-chat-hf",
    draft_model_path="JackFram/llama-68m",
    enable_osd=True,
    osd_learning_rate=5e-9,
    osd_batch_size=16,
    osd_max_buffer_size=1000,
    osd_train_steps_per_update=10,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True,
    device_map="auto"
)
model.eval()

output_ids = model.spgenerate(
    input_ids,
    temperature=0,
    max_new_tokens=1024,
    nodes=50,
    threshold=0.7,
    max_depth=10
)
```

## Core Components

### 1. SPModel

Main model class integrating OPT-Tree and OSD functionality:

- `spgenerate()`: Speculative decoding generation method
- `enable_osd`: Whether OSD training is enabled
- `osd_trainer`: OSD trainer instance (if enabled)

### 2. OSDTrainer

Online training manager:

- `OSDBuffer`: Buffer storing error samples
- `step()`: Execute one training step, processing samples in the buffer
- Automatically handles gradient clipping, model corruption detection, etc.

### 3. Tree

Tree structure management:

- `initialize()`: Initialize tree structure
- `add()`: Add new nodes
- Manages parent-child relationships and attention masks between nodes

### 4. verify Function

Validates draft model output and identifies error positions:

- Compares draft and target model distributions
- Decides accept/reject based on threshold
- Collects error samples into OSD buffer

## OSD Parameters

- `osd_learning_rate`: Learning rate, recommended to use very small values (e.g., 5e-9) to avoid gradient explosion
- `osd_batch_size`: Batch size, affects training stability and memory usage
- `osd_max_buffer_size`: Maximum buffer capacity for storing error samples
- `osd_train_steps_per_update`: Number of training steps per update

## Notes

1. **Gradient Stability**: When using OSD training, it is recommended to use `float32` precision, small learning rate, and appropriate batch size
2. **Memory Usage**: Tree node count (`nodes`) and batch size affect GPU memory usage
3. **Model Corruption Detection**: OSD trainer automatically detects if model parameters are corrupted (NaN/Inf) and stops the program if detected

## Demo Scripts

- `demo_opt_classic.py`: Basic demo using Llama-2-7B
- `demo_opt_classic_tinyllama.py`: Full demo using TinyLlama (requires ~6-8GB GPU memory)
- `demo_opt_classic_tinyllama_lite.py`: Lightweight demo using TinyLlama (requires ~3-4GB GPU memory)
- `demo_opt_classic_with_osd.py`: Demo with OSD enabled

## Citation

If you use this code, please cite the original OPT-Tree paper.
