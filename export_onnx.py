import torch
from fast_scnn import make_fast_scnn

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # must match training config
    input_channels = 3
    num_classes = 1
    image_h, image_w = 360, 640

    model = make_fast_scnn(input_channel=input_channels, num_classes=num_classes).to(device)
    model.load_state_dict(torch.load("fast_scnn.pth", map_location=device))
    model.eval()

    dummy_input = torch.randn(1, input_channels, image_h, image_w, device=device)

    torch.onnx.export(
        model,
        dummy_input,
        "fast_scnn.onnx",
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )

    print("Exported ONNX model to fast_scnn.onnx")

if __name__ == "__main__":
    main()