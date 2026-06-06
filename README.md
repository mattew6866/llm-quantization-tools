# LLM Quantization Tools 🗜️

A comprehensive toolkit for quantizing Large Language Models for efficient inference on AMD ROCm and other GPU platforms.

## Overview

This repository provides tools, scripts, and utilities for quantizing LLMs using various methods (AWQ, GPTQ, GGUF, BitsAndBytes) with optimized support for AMD Instinct GPUs.

## 🎯 Features

- **Multi-Method Support**: AWQ, GPTQ, GGUF, BitsAndBytes, SqueezeLLM
- **ROCm Optimized**: Specific optimizations for AMD MI300X, MI250, MI210
- **Batch Processing**: Quantize multiple models in parallel
- **Quality Metrics**: Perplexity and benchmark comparisons before/after quantization
- **Memory Profiling**: Track GPU memory usage during quantization
- **Auto-Optimization**: Automatic parameter tuning based on target hardware

## 📁 Repository Structure

```
llm-quantization-tools/
├── quantizers/
│   ├── awq_quantizer.py          # AWQ quantization
│   ├── gptq_quantizer.py         # GPTQ quantization
│   ├── gguf_converter.py         # GGUF conversion + quantization
│   ├── bnb_quantizer.py          # BitsAndBytes quantization
│   └── base_quantizer.py         # Base class
├── tools/
│   ├── benchmark.py              # Quantization quality benchmark
│   ├── memory_profiler.py        # GPU memory profiling
│   ├── model_analyzer.py         # Model architecture analysis
│   └── perplexity_eval.py        # Perplexity evaluation
├── configs/
│   ├── awq_config.yaml           # AWQ default settings
│   ├── gptq_config.yaml          # GPTQ default settings
│   └── gguf_config.yaml          # GGUF conversion settings
├── scripts/
│   ├── batch_quantize.sh         # Batch quantization script
│   ├── compare_methods.py        # Compare different methods
│   └── optimize_for_hardware.py  # Hardware-specific optimization
├── examples/
│   ├── llama3_awq_example.py     # Llama 3 AWQ example
│   ├── mistral_gptq_example.py   # Mistral GPTQ example
│   └── deepseek_gguf_example.py  # DeepSeek GGUF example
├── tests/
│   ├── test_awq.py
│   ├── test_gptq.py
│   └── test_gguf.py
├── requirements.txt
├── setup.py
└── LICENSE
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/mattew6866/llm-quantization-tools.git
cd llm-quantization-tools

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

### Basic Usage

```python
from quantizers import AWQQuantizer, GPTQQuantizer, GGUFConverter

# AWQ Quantization
awq = AWQQuantizer(
    model="meta-llama/Llama-3-8B",
    bits=4,
    group_size=128
)
awq.quantize(output_dir="./models/llama3-8b-awq")

# GPTQ Quantization
gptq = GPTQQuantizer(
    model="meta-llama/Llama-3-8B",
    bits=4,
    group_size=128
)
gptq.quantize(output_dir="./models/llama3-8b-gptq")

# GGUF Conversion
gguf = GGUFConverter(
    model="meta-llama/Llama-3-8B",
    quant_type="Q4_K_M"
)
gguf.convert(output_path="./models/llama3-8b-Q4_K_M.gguf")
```

### Command Line Interface

```bash
# AWQ quantization
python -m quantizers.awq_quantizer \
    --model meta-llama/Llama-3-8B \
    --bits 4 \
    --output ./models/llama3-8b-awq

# GPTQ quantization
python -m quantizers.gptq_quantizer \
    --model meta-llama/Llama-3-8B \
    --bits 4 \
    --output ./models/llama3-8b-gptq

# GGUF conversion
python -m quantizers.gguf_converter \
    --model meta-llama/Llama-3-8B \
    --quant-type Q4_K_M \
    --output ./models/llama3-8b-Q4_K_M.gguf

# Compare methods
python scripts/compare_methods.py \
    --model meta-llama/Llama-3-8B \
    --methods awq,gptq,gguf \
    --output comparison_report.html
```

## 📊 Quantization Methods Comparison

| Method | Bits | Speed | Quality | Memory | ROCm Support |
|--------|------|-------|---------|--------|--------------|
| AWQ | 4 | Fast | Excellent | Low | ✅ Full |
| GPTQ | 4 | Medium | Good | Low | ✅ Full |
| GGUF | 2-8 | Fast | Varies | Very Low | ✅ Full |
| BitsAndBytes | 4/8 | Slow | Good | Medium | ⚠️ Limited |
| SqueezeLLM | 4 | Fast | Good | Low | ✅ Full |

## 🎯 ROCm-Specific Optimizations

### Memory Optimization

```python
# For MI300X with 192GB HBM3
quantizer = AWQQuantizer(
    model="meta-llama/Llama-3-70B",
    bits=4,
    group_size=128,
    # ROCm-specific settings
    device="cuda:0",
    dtype=torch.float16,
    low_cpu_mem_usage=True
)
```

### Batch Processing for ROCm

```bash
# Quantize multiple models in sequence
python scripts/batch_quantize.py \
    --models meta-llama/Llama-3-8B,mistralai/Mistral-7B,codellama/CodeLlama-13B \
    --method awq \
    --bits 4 \
    --output ./quantized_models/
```

## 📈 Benchmarking

### Compare Quantization Quality

```bash
# Run perplexity evaluation
python tools/perplexity_eval.py \
    --model ./models/llama3-8b-awq \
    --dataset wikitext \
    --output perplexity_report.json

# Run inference benchmark
python tools/benchmark.py \
    --model ./models/llama3-8b-awq \
    --backend vllm \
    --requests 100 \
    --output benchmark_report.json
```

### Sample Results

| Model | Method | Bits | Perplexity | Throughput | Memory |
|-------|--------|------|------------|------------|--------|
| Llama 3 8B | FP16 | 16 | 5.89 | 2,847 tok/s | 16GB |
| Llama 3 8B | AWQ | 4 | 6.12 | 4,123 tok/s | 6GB |
| Llama 3 8B | GPTQ | 4 | 6.18 | 3,847 tok/s | 6GB |
| Llama 3 8B | GGUF Q4_K_M | 4 | 6.24 | 3,521 tok/s | 5GB |

## 🔧 Advanced Configuration

### Custom Quantization Config

```yaml
# configs/custom_awq.yaml
method: awq
bits: 4
group_size: 64
zero_point: true
version: "GEMM"
calibration_samples: 128
max_memory: "180GB"
```

### Hardware-Specific Tuning

```python
# Optimize for specific hardware
from tools.optimize_for_hardware import optimize_quantization

config = optimize_quantization(
    model="meta-llama/Llama-3-70B",
    target_gpu="MI300X",
    target_memory_gb=192,
    target_throughput=1000  # tokens/second
)
```

## 🤝 Contributing

Contributions are welcome! Please read the [contribution guidelines](CONTRIBUTING.md) first.

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- AMD ROCm team for GPU computing platform
- AutoAWQ team for AWQ quantization
- AutoGPTQ team for GPTQ quantization
- llama.cpp team for GGUF format
- Hugging Face for model hosting
