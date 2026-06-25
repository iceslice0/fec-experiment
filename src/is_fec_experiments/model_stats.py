#!/usr/bin/env python3
"""Summarize architecture statistics for registered Torchvision models."""

from __future__ import annotations

import argparse
import json
from math import prod
from pathlib import Path
from typing import Any

import torch.nn as nn

from is_fec_experiments.model_registry import (
    MODEL_SPECS,
    available_models,
    final_linear_module_name,
)


def direct_parameter_count(module: nn.Module) -> int:
    return sum(param.numel() for param in module.parameters(recurse=False))


def direct_weight_count(module: nn.Module) -> int:
    weight = getattr(module, "weight", None)
    if weight is None:
        return 0
    return int(weight.numel())


def kernel_shape(module: nn.Module) -> tuple[int, ...] | None:
    kernel = getattr(module, "kernel_size", None)
    if kernel is None or direct_weight_count(module) == 0:
        return None
    if isinstance(kernel, int):
        return (kernel,)
    return tuple(int(value) for value in kernel)


def summarize_model(model_name: str) -> dict[str, Any]:
    try:
        from torchvision import models
    except ImportError as exc:
        raise ImportError(
            "Missing dependency: torchvision. Install project dependencies first."
        ) from exc

    factory_name, weights_name, feature_module = MODEL_SPECS[model_name]
    model = getattr(models, factory_name)(weights=None)

    total_parameters = sum(param.numel() for param in model.parameters())
    trainable_parameters = sum(param.numel() for param in model.parameters() if param.requires_grad)

    leaf_layers = 0
    parameterized_layers = 0
    kernel_layers = 0
    kernel_weight_count = 0
    weighted_kernel_area_sum = 0
    max_kernel_area = 0
    max_kernel_shape: tuple[int, ...] | None = None
    module_type_counts: dict[str, int] = {}

    for module in model.modules():
        children = list(module.children())
        if not children:
            leaf_layers += 1
            module_type = type(module).__name__
            module_type_counts[module_type] = module_type_counts.get(module_type, 0) + 1

        if direct_parameter_count(module):
            parameterized_layers += 1

        shape = kernel_shape(module)
        if shape is None:
            continue

        weight_count = direct_weight_count(module)
        area = prod(shape)
        kernel_layers += 1
        kernel_weight_count += weight_count
        weighted_kernel_area_sum += area * weight_count
        if area > max_kernel_area:
            max_kernel_area = area
            max_kernel_shape = shape

    weighted_avg_kernel_area = (
        weighted_kernel_area_sum / kernel_weight_count if kernel_weight_count else None
    )

    return {
        "factory": factory_name,
        "weights_enum": weights_name,
        "feature_module": feature_module,
        "final_linear_module": final_linear_module_name(model_name),
        "parameters": {
            "total": int(total_parameters),
            "trainable": int(trainable_parameters),
        },
        "layers": {
            "leaf_modules": leaf_layers,
            "parameterized_modules": parameterized_layers,
            "leaf_module_type_counts": dict(sorted(module_type_counts.items())),
        },
        "kernels": {
            "definition": "Product of spatial kernel dimensions for modules with kernel_size and a direct weight tensor.",
            "weighted_by": "Number of scalar entries in the module's direct weight tensor.",
            "layers_counted": kernel_layers,
            "scalar_weights_counted": int(kernel_weight_count),
            "max_area": int(max_kernel_area) if max_kernel_shape is not None else None,
            "max_shape": list(max_kernel_shape) if max_kernel_shape is not None else None,
            "weighted_avg_area": weighted_avg_kernel_area,
        },
    }


def write_json(data: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Calculate parameter, layer, and kernel-size statistics for registered models."
    )
    parser.add_argument(
        "--model",
        action="append",
        choices=available_models(),
        help="Model to summarize. Repeat to select multiple models. Default: all registered models.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/model_stats.json"),
        help="Output JSON path. Default: outputs/model_stats.json.",
    )
    args = parser.parse_args(argv)

    model_names = args.model if args.model else available_models()
    result = {
        "metadata": {
            "models": list(model_names),
            "model_count": len(model_names),
            "weights_loaded": False,
            "notes": [
                "Models are instantiated with weights=None to avoid pretrained weight downloads.",
                "Kernel statistics are computed over modules with kernel_size and a direct weight tensor.",
            ],
        },
        "models": {},
    }

    for model_name in model_names:
        result["models"][model_name] = summarize_model(model_name)

    write_json(result, args.out)
    print(f"Wrote model statistics JSON: {args.out}")


if __name__ == "__main__":
    main()
