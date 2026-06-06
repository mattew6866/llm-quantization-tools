"""AWQ Quantizer for LLMs"""

import os
import sys
import time
import logging
import argparse
from typing import Optional
from pathlib import Path

from .base_quantizer import BaseQuantizer, QuantizationConfig, QuantizationResult

logger = logging.getLogger(__name__)


class AWQQuantizer(BaseQuantizer):
    """AWQ (Activation-aware Weight Quantization) quantizer."""

    def __init__(self, config: QuantizationConfig):
        super().__init__(config)
        self.method = "awq"

    def load_model(self):
        """Load model for AWQ quantization."""
        try:
            from awq import AutoAWQForCausalLM
            from transformers import AutoTokenizer
        except ImportError:
            logger.error("AutoAWQ not installed. Install with: pip install autoawq")
            sys.exit(1)

        logger.info(f"Loading model: {self.config.model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True
        )

        self.model = AutoAWQForCausalLM.from_pretrained(
            self.config.model_name,
            **{
                "low_cpu_mem_usage": self.config.low_cpu_mem_usage,
                "use_cache": False,
                "device_map": self.config.device,
            }
        )

        logger.info("Model loaded successfully")

    def quantize(self, output_dir: Optional[str] = None) -> str:
        """Quantize model using AWQ."""
        if self.model is None:
            self.load_model()

        output_path = output_dir or os.path.join(
            self.config.output_dir,
            f"{Path(self.config.model_name).name}-awq-{self.config.bits}bit"
        )

        logger.info(f"Starting AWQ quantization (bits={self.config.bits}, group_size={self.config.group_size})")

        # Record start time
        start_time = time.time()

        # Get original model size
        original_size = self.get_model_size(self.config.model_name) if os.path.exists(self.config.model_name) else 0

        # Quantization config
        quant_config = {
            "zero_point": True,
            "q_group_size": self.config.group_size,
            "w_bit": self.config.bits,
            "version": "GEMM"
        }

        # Run quantization
        self.model.quantize(
            self.tokenizer,
            quant_config=quant_config,
        )

        # Calculate metrics
        quantization_time = time.time() - start_time

        # Save quantized model
        self.save(output_path)

        # Get quantized model size
        quantized_size = self.get_model_size(output_path)

        # Create result
        self.result = QuantizationResult(
            model_name=self.config.model_name,
            method=self.method,
            bits=self.config.bits,
            output_path=output_path,
            original_size_gb=original_size,
            quantized_size_gb=quantized_size,
            compression_ratio=original_size / quantized_size if quantized_size > 0 else 0,
            quantization_time_seconds=quantization_time,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S")
        )

        # Save metadata
        self.save_metadata(output_path, self.result)

        logger.info(f"AWQ quantization complete: {output_path}")
        logger.info(f"Time: {quantization_time:.2f}s | Size: {original_size:.2f}GB -> {quantized_size:.2f}GB")

        return output_path

    def save(self, output_path: str):
        """Save quantized model."""
        logger.info(f"Saving quantized model to {output_path}")

        os.makedirs(output_path, exist_ok=True)

        self.model.save_quantized(output_path)
        self.tokenizer.save_pretrained(output_path)

        logger.info("Model saved successfully")


def main():
    parser = argparse.ArgumentParser(description="AWQ Quantization")
    parser.add_argument("--model", required=True, help="Model name or path")
    parser.add_argument("--bits", type=int, default=4, help="Quantization bits")
    parser.add_argument("--group-size", type=int, default=128, help="Group size")
    parser.add_argument("--output", default="./quantized_models", help="Output directory")
    parser.add_argument("--device", default="cuda", help="Device")

    args = parser.parse_args()

    config = QuantizationConfig(
        model_name=args.model,
        bits=args.bits,
        group_size=args.group_size,
        output_dir=args.output,
        device=args.device
    )

    quantizer = AWQQuantizer(config)
    quantizer.quantize()


if __name__ == "__main__":
    main()
