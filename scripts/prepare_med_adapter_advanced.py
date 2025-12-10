# prepare_med_adapter_advanced.py
import os
import torch
import torch.nn as nn

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
)

MODEL_SRC = "/data/yuu/ai-data/yuu/weights/Qwen/Qwen2.5-VL-3B-Instruct"   # model gốc
MODEL_OUT = "/data/yuu/ai-data/yuu/weights/Qwen/Qwen2.5-VL-3B-MedAdapter-Advanced"  # output

device = "cuda" if torch.cuda.is_available() else "cpu"

os.environ["USE_DEEPSPEED"] = "0"
os.environ["ACCELERATE_DISABLE_RICH"] = "1"


class MedImageAdapter(nn.Module):
    """
    Medical Vision Adapter đặt *trước* projector (ở đây là model.visual.merger.mlp).
    - Nhận input là:
        + visual tokens dạng (B, T, C) hoặc (B, C) với C = in_dim
        + tùy chọn: ảnh thô (B, in_channels, H, W) -> global feature (B, in_dim)
    - Học 1 MLP nhỏ: in_dim -> hidden -> in_dim (giữ cùng chiều để không phá projector).
    - Có residual gating: y = (1 - alpha) * x + alpha * f(x)
    """

    def __init__(
        self,
        in_channels: int = 1,      # ảnh y khoa thường là grayscale
        in_dim: int = 1024,
        hidden_mult: float = 2.0,
        use_layernorm: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.in_dim = in_dim

        # branch cho ảnh thô (B, C, H, W) -> (B, in_dim)
        self.conv_img = nn.Conv2d(in_channels, in_dim, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        hidden = int(hidden_mult * in_dim)

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, in_dim),
        )

        self.ln = nn.LayerNorm(in_dim) if use_layernorm else nn.Identity()

        # residual gating: bắt đầu gần identity, rồi học dần
        self.rescale = nn.Parameter(torch.tensor(0.1))

    def _forward_vec(self, x_flat: torch.Tensor) -> torch.Tensor:
        """
        x_flat: (N, in_dim)
        Trả về: (N, in_dim) với residual gating.
        """
        assert x_flat.dim() == 2 and x_flat.size(-1) == self.in_dim
        base = x_flat
        out = self.mlp(x_flat)
        out = self.ln(out)
        # y = (1 - alpha) * x + alpha * f(x)
        return (1.0 - self.rescale) * base + self.rescale * out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Hỗ trợ:
        - (B, in_channels, H, W)  -> (B, in_dim)
        - (B, T, in_dim)          -> (B, T, in_dim)
        - (B, in_dim)             -> (B, in_dim)
        """
        if x.dim() == 4:
            # Ảnh thô: (B, C, H, W)
            B, C, H, W = x.shape
            if C != self.in_channels:
                raise ValueError(
                    f"MedImageAdapter expects {self.in_channels} channels, got {C}."
                )
            x = self.conv_img(x)           # (B, in_dim, H, W)
            x = self.pool(x)               # (B, in_dim, 1, 1)
            x = x.view(B, self.in_dim)     # (B, in_dim)
            return self._forward_vec(x)

        elif x.dim() == 3:
            # Visual tokens: (B, T, C)
            B, T, C = x.shape
            if C != self.in_dim:
                raise ValueError(
                    f"MedImageAdapter expects last dim = {self.in_dim}, got {C}."
                )
            x_flat = x.view(B * T, C)
            y_flat = self._forward_vec(x_flat)
            return y_flat.view(B, T, self.in_dim)

        elif x.dim() == 2:
            # (B, C)
            if x.size(-1) != self.in_dim:
                raise ValueError(
                    f"MedImageAdapter expects last dim = {self.in_dim}, got {x.size(-1)}."
                )
            return self._forward_vec(x)

        else:
            raise ValueError(f"Unsupported input shape for MedImageAdapter: {x.shape}")


class MedProjectorWrapper(nn.Module):
    """
    Bọc *projector* (ở đây là model.visual.merger.mlp):
        x (vision features) -> MedImageAdapter -> projector gốc (mlp)
    Giúp thêm 1 tầng "medical alignment" trước khi map sang không gian LLM.
    """

    def __init__(self, base_proj: nn.Module, med_adapter: MedImageAdapter):
        super().__init__()
        self.base_proj = base_proj
        self.med_adapter = med_adapter

    def forward(self, x, *args, **kwargs):
        # x có thể là (B, T, C) hoặc (N, C) từ vision tower / merger
        x = self.med_adapter(x)
        return self.base_proj(x, *args, **kwargs)


def main():
    print(f"Loading Qwen2.5-VL-3B-Instruct from: {MODEL_SRC}")

    # nên dùng transformers mới, có Qwen2_5_VL built-in
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_SRC,
        torch_dtype=torch.bfloat16,   # hoặc float32
        device_map={"": "cpu"},
    )

    processor = AutoProcessor.from_pretrained(MODEL_SRC)

    # ======================
    # 1) XÁC ĐỊNH PROJECTOR
    # ======================
    # Từ dump bạn gửi, ta thấy:
    #   model.visual.merger.mlp : Sequential(Linear -> GELU -> Linear)
    # Đây chính là “projector” từ vision_dim -> text_hidden_dim.
    #
    # Vậy ta truy cập trực tiếp:
    visual = model.model.visual            # Qwen2_5_VisionTransformerPretrainedModel
    merger = visual.merger                 # Qwen2_5_VLPatchMerger
    proj_mod = merger.mlp                  # nn.Sequential

    print(f"[Info] Using projector module: model.model.visual.merger.mlp ({type(proj_mod)})")

    # Lấy in_dim từ Linear đầu tiên trong mlp
    first_linear = None
    for m in proj_mod.modules():
        if isinstance(m, nn.Linear):
            first_linear = m
            break

    if first_linear is None:
        raise RuntimeError("Không tìm thấy nn.Linear trong visual.merger.mlp để suy ra in_dim.")

    in_dim = first_linear.in_features
    print(f"[Info] Medical adapter input dim = {in_dim}")

    # ======================
    # 2) TẠO ADAPTER & BỌC PROJECTOR
    # ======================
    med_adapter = MedImageAdapter(
        in_channels=1,      # ảnh y khoa grayscale
        in_dim=in_dim,
        hidden_mult=2.0,
        use_layernorm=True,
    )

    wrapped_proj = MedProjectorWrapper(base_proj=proj_mod, med_adapter=med_adapter)

    # Gán lại vào đúng chỗ
    visual.merger.mlp = wrapped_proj
    print("[Info] Wrapped model.model.visual.merger.mlp with MedProjectorWrapper.")

    # ======================
    # 3) ĐÓNG BĂNG & MỞ BĂNG THAM SỐ
    # ======================
    # - Freeze toàn bộ mô hình
    # - Chỉ train:
    #     + med_adapter
    #     + projector gốc bên trong wrapper (wrapped_proj.base_proj)
    for name, p in model.named_parameters():
        p.requires_grad = False

    for name, p in med_adapter.named_parameters():
        p.requires_grad = True

    for name, p in wrapped_proj.base_proj.named_parameters():
        p.requires_grad = True

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Info] Total params      : {total/1e6:.2f} M")
    print(f"[Info] Trainable params  : {trainable/1e6:.2f} M")

    # ======================
    # 4) LƯU LẠI MODEL + PROCESSOR
    # ======================
    os.makedirs(MODEL_OUT, exist_ok=True)
    print(f"[Info] Saving MedAdapter model to: {MODEL_OUT}")

    model.save_pretrained(MODEL_OUT)
    processor.save_pretrained(MODEL_OUT)

    print("[Done] Saved model with Medical Vision Adapter (Advanced).")


if __name__ == "__main__":
    main()
