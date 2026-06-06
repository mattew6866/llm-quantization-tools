"""LLM Quantization Tools - Base Quantizer"""

import os
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class QuantizationConfig:
    """Base quantization configuration."""
    model_name: str
    bits: int = 4
    group_size: int = 128
    output_dir: str = "./quantized_models"
    device: str = "cuda"
    dtype: str = "float16"
    low_cpu_mem_usage: bool = True


@dataclass
class QuantizationResult:
    """Quantization result metadata."""
    model_name: str
    method: str
    bits: int
    output_path: str
    original_size_gb: float
    quantized_size_gb: float
    compression_ratio: float
    quantization_time_seconds: float
    timestamp: str


class BaseQuantizer(ABC):
    """Base class for all quantizers."""

    def __init__(self, config: QuantizationConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.result = None

    @abstractmethod
    def load_model(self):
        """Load the model for quantization."""
        pass

    @abstractmethod
    def quantize(self, output_dir: Optional[str] = None) -> str:
        """Quantize the model and return output path."""
        pass

    @abstractmethod
    def save(self, output_path: str):
        """Save the quantized model."""
        pass

    def get_model_size(self, path: str) -> float:
        """Get model size in GB."""
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(path):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                total_size += os.path.getsize(fp)
        return total_size / (1024 ** 3)

    def save_metadata(self, output_path: str, result: QuantizationResult):
        """Save quantization metadata."""
        metadata_path = os.path.join(output_path, "quantization_metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(asdict(result), f, indent=2)
        logger.info(f"Metadata saved to {metadata_path}")

    def validate_output(self, output_path: str) -> bool:
        """Validate quantized model output."""
        if not os.path.exists(output_path):
            logger.error(f"Output path does not exist: {output_path}")
            return False

        # Check for model files
        model_files = list(Path(output_path).glob("*.bin")) + \
                     list(Path(output_path).glob("*.safetensors")) + \
                     list(Path(output_path).glob("*.gguf"))

        if not model_files:
            logger.error(f"No model files found in {output_path}")
            return False

        logger.info(f"Validation passed: {len(model_files)} model files found")
        return True
