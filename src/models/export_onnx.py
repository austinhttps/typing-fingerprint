"""Model exporter to optimized ONNX format for accelerated CPU inference."""

import os

import torch

from src.models.network import TypingFingerprintNet


def export_to_onnx(model_path: str = "models/model.onnx", seq_len: int = 40):
    """Exports TypingFingerprintNet PyTorch weights into ONNX format."""
    os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
    model = TypingFingerprintNet(input_dim=5, embedding_dim=64)
    model.eval()

    dummy_input = torch.randn(1, seq_len, 5, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        model_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["keystroke_sequence"],
        output_names=["embedding"],
        dynamic_axes={
            "keystroke_sequence": {0: "batch_size"},
            "embedding": {0: "batch_size"}
        }
    )
    print(f"Successfully exported model to ONNX: {model_path}")


if __name__ == "__main__":
    export_to_onnx()
