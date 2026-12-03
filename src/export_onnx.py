import numpy as np
import torch
from train import PointingCNNBiGRU

ckpt = torch.load("best_model_v3.pt", map_location="cpu", weights_only=False)

model = PointingCNNBiGRU(in_features=192, hidden_dim=64)
model.load_state_dict(ckpt["model_state"])
model.eval()

# Dummy input con batch dinamico: (batch, 20, 192)
dummy_x = torch.randn(1, 20, 192, dtype=torch.float32)

torch.onnx.export(
    model,
    dummy_x,
    "pointing_model.onnx",
    input_names=["features"],
    output_names=["logits"],
    dynamic_axes={"features": {0: "batch_size"}, "logits": {0: "batch_size"}},
    opset_version=17,
)

np.savez(
    "norm_params.npz",
    mean=ckpt["mean"].astype(np.float32),
    std=ckpt["std"].astype(np.float32),
    tau=np.float32(ckpt["tau"]),
)
print(f"Esportazione completata (tau={ckpt['tau']:.2f})")