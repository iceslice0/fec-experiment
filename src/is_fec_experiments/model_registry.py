"""Torchvision model helpers used by the inversion experiment."""

from __future__ import annotations

from math import isqrt

MODEL_SPECS = {
    "regnet_x_400mf": ("regnet_x_400mf", "RegNet_X_400MF_Weights", "trunk_output"),
    "regnet_y_400mf": ("regnet_y_400mf", "RegNet_Y_400MF_Weights", "trunk_output"),
    "regnet_x_800mf": ("regnet_x_800mf", "RegNet_X_800MF_Weights", "trunk_output"),
    "regnet_y_800mf": ("regnet_y_800mf", "RegNet_Y_800MF_Weights", "trunk_output"),
    "regnet_x_1_6gf": ("regnet_x_1_6gf", "RegNet_X_1_6GF_Weights", "trunk_output"),
    "regnet_y_1_6gf": ("regnet_y_1_6gf", "RegNet_Y_1_6GF_Weights", "trunk_output"),
    "regnet_x_3_2gf": ("regnet_x_3_2gf", "RegNet_X_3_2GF_Weights", "trunk_output"),
    "regnet_y_3_2gf": ("regnet_y_3_2gf", "RegNet_Y_3_2GF_Weights", "trunk_output"),
    "regnet_x_8gf": ("regnet_x_8gf", "RegNet_X_8GF_Weights", "trunk_output"),
    "regnet_y_8gf": ("regnet_y_8gf", "RegNet_Y_8GF_Weights", "trunk_output"),
    "regnet_x_16gf": ("regnet_x_16gf", "RegNet_X_16GF_Weights", "trunk_output"),
    "regnet_y_16gf": ("regnet_y_16gf", "RegNet_Y_16GF_Weights", "trunk_output"),
    "regnet_x_32gf": ("regnet_x_32gf", "RegNet_X_32GF_Weights", "trunk_output"),
    "regnet_y_32gf": ("regnet_y_32gf", "RegNet_Y_32GF_Weights", "trunk_output"),
    "resnet18": ("resnet18", "ResNet18_Weights", "layer4"),
    "resnet34": ("resnet34", "ResNet34_Weights", "layer4"),
    "resnet50": ("resnet50", "ResNet50_Weights", "layer4"),
    "resnet101": ("resnet101", "ResNet101_Weights", "layer4"),
    "resnet152": ("resnet152", "ResNet152_Weights", "layer4"),
    "efficientnet_b0": ("efficientnet_b0", "EfficientNet_B0_Weights", "features"),
    "efficientnet_b1": ("efficientnet_b1", "EfficientNet_B1_Weights", "features"),
    "efficientnet_b2": ("efficientnet_b2", "EfficientNet_B2_Weights", "features"),
    "convnext_tiny": ("convnext_tiny", "ConvNeXt_Tiny_Weights", "features"),
    "convnext_small": ("convnext_small", "ConvNeXt_Small_Weights", "features"),
    "convnext_base": ("convnext_base", "ConvNeXt_Base_Weights", "features"),
    "vit_b_16": ("vit_b_16", "ViT_B_16_Weights", "encoder"),
    "vit_b_32": ("vit_b_32", "ViT_B_32_Weights", "encoder"),
    "vit_l_16": ("vit_l_16", "ViT_L_16_Weights", "encoder"),
}


def available_models() -> tuple[str, ...]:
    return tuple(MODEL_SPECS)


def load_model(name: str):
    """Load a pretrained Torchvision model, triggering its weight download."""
    if name not in MODEL_SPECS:
        choices = ", ".join(available_models())
        raise ValueError(f"Unknown model '{name}'. Choices: {choices}")

    try:
        from torchvision import models
    except ImportError as exc:
        raise ImportError(
            "Missing dependency: torchvision. Install project dependencies first."
        ) from exc

    factory_name, weights_name, _ = MODEL_SPECS[name]
    factory = getattr(models, factory_name)
    weights = getattr(models, weights_name).DEFAULT
    return factory(weights=weights)


def feature_module_name(name: str) -> str:
    if name not in MODEL_SPECS:
        choices = ", ".join(available_models())
        raise ValueError(f"Unknown model '{name}'. Choices: {choices}")
    return MODEL_SPECS[name][2]


def final_linear_module_name(name: str) -> str:
    if name not in MODEL_SPECS:
        choices = ", ".join(available_models())
        raise ValueError(f"Unknown model '{name}'. Choices: {choices}")
    if name.startswith(("regnet_", "resnet")):
        return "fc"
    if name.startswith("efficientnet_"):
        return "classifier.1"
    if name.startswith("convnext_"):
        return "classifier.2"
    if name.startswith("vit_"):
        return "heads.head"
    raise ValueError(f"No final linear module registered for model '{name}'")


def get_feature_module(model, name: str):
    return model.get_submodule(feature_module_name(name))


def adapt_feature_output(name: str, output):
    """Convert model-specific hook outputs to a common channel-first feature tensor."""
    if not name.startswith("vit_") or output.ndim != 3:
        return output

    patch_tokens = output[:, 1:, :]
    grid_size = isqrt(patch_tokens.shape[1])
    if grid_size * grid_size != patch_tokens.shape[1]:
        raise ValueError(
            f"Cannot reshape ViT patch tokens to square grid: {tuple(output.shape)}"
        )
    return patch_tokens.transpose(1, 2).reshape(
        output.shape[0], output.shape[2], grid_size, grid_size
    )


def available_regnet_models() -> tuple[str, ...]:
    return tuple(name for name in MODEL_SPECS if name.startswith("regnet_"))


def load_regnet_model(name: str):
    if name not in available_regnet_models():
        choices = ", ".join(available_regnet_models())
        raise ValueError(f"Unknown RegNet model '{name}'. Choices: {choices}")
    return load_model(name)
