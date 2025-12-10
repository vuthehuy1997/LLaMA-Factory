# prepare_med_adapter.py
import os
import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig, AutoTokenizer

MODEL_SRC = "/data/yuu/ai-data/yuu/weights/Qwen/Qwen2.5-VL-3B-Instruct"  # đường dẫn model gốc
MODEL_OUT = "/data/yuu/ai-data/yuu/weights/Qwen/Qwen2.5-VL-3B-MedAdapter"  # output

device = "cuda" if torch.cuda.is_available() else "cpu"

os.environ["USE_DEEPSPEED"] = "0"
os.environ["ACCELERATE_DISABLE_RICH"] = "1"


class MedImageAdapter(nn.Module):
    """
    Adapter to insert between visual encoder output and LLM projection.
    - accepts either image tensor (B,C,H,W) or visual tokens.
    - if input is grayscale (C==1) convert to 3 channels via conv1x1.
    - map in_dim -> out_dim (LLM hidden size) via small MLP.
    """
    def __init__(self, in_channels=3, in_dim=1024, out_dim=4096, hidden=2048, use_layernorm=True):
        super().__init__()
        # conv to convert 1->3 if needed (kept as conv so it's cheap)
        self.conv1x1 = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        # flatten & linear projection
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )
        self.use_layernorm = use_layernorm
        self.ln = nn.LayerNorm(out_dim) if use_layernorm else nn.Identity()
        # small residual gating
        self.rescale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        # If x is images tensor (B,C,H,W)
        if x.dim() == 4:
            # convert channel if needed
            x = self.conv1x1(x)
            # compute global pooled feature
            x = self.pool(x)  # B, C, 1, 1
            x = x.view(x.size(0), -1)  # B, C
        # else, x may already be feature vectors B, in_dim
        out = self.mlp(x)
        out = self.ln(out)
        return out * self.rescale + out * (1.0 - self.rescale)  # residual-ish (keeps gradient)

def find_visual_attrs(model):
    """
    Heuristics to find visual encoder and projection names.
    Returns tuple (visual_attr_name, proj_attr_name) or (None,None)
    """
    vis_name = None
    proj_name = None
    for name, module in model.named_modules():
        lname = name.lower()
        if ("vision" in lname or "visual" in lname or "image" in lname) and any([
            isinstance(module, nn.Conv2d),
            isinstance(module, nn.Module)
        ]):
            # prefer something with "encoder" or "tower"
            if "encoder" in lname or "tower" in lname or "backbone" in lname:
                vis_name = name
                break
            if vis_name is None:
                vis_name = name
    # find projection-like modules
    for name, module in model.named_modules():
        lname = name.lower()
        if "proj" in lname or "projection" in lname or "visual_to" in lname or "vision_proj" in lname:
            proj_name = name
            break
    return vis_name, proj_name

def set_attr_from_name(root, dotted_name, new_module):
    parts = dotted_name.split(".")
    target = root
    for p in parts[:-1]:
        target = getattr(target, p)
    setattr(target, parts[-1], new_module)

def get_attr_from_name(root, dotted_name):
    parts = dotted_name.split(".")
    target = root
    for p in parts:
        target = getattr(target, p)
    return target

def main():
    print("Loading model from:", MODEL_SRC)
    # Use AutoModel to be general; Qwen may have custom class, trust_remote_code=True to allow it.
    # model = AutoModel.from_pretrained(MODEL_SRC, trust_remote_code=True)
    # model.to(device)
    model = AutoModel.from_pretrained(
        MODEL_SRC,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,   # hoặc float32 nếu CPU không hỗ trợ bf16
        device_map="cpu",             # ép toàn bộ sang CPU
        low_cpu_mem_usage=False       # load đầy đủ, không lazy
    )

    vis_name, proj_name = find_visual_attrs(model)
    print("Found visual attr:", vis_name)
    print("Found proj attr:", proj_name)

    # Determine in_dim and out_dim heuristically
    # We'll try to inspect a plausible projection layer or config
    in_dim = 1024
    out_dim = getattr(model.config, "hidden_size", getattr(model.config, "dim", 4096))

    # create adapter
    adapter = MedImageAdapter(in_channels=1, in_dim=in_dim, out_dim=out_dim)
    # adapter.to(device)

    if vis_name:
        print(f"Attaching adapter as {vis_name}._med_adapter (keeps original encoder)")
        vis_module = get_attr_from_name(model, vis_name)
        # attach adapter as attribute so forward can call it if needed by template
        setattr(vis_module, "_med_adapter", adapter)
    else:
        # fallback: attach to root as med_adapter
        print("No visual encoder found; attaching adapter to model.med_adapter")
        setattr(model, "med_adapter", adapter)

    # freeze everything except adapter params
    for name, p in model.named_parameters():
        p.requires_grad = False
    for name, p in adapter.named_parameters():
        p.requires_grad = True

    # also unfreeze projection if we found it and want to tune (optional)
    if proj_name:
        try:
            proj_mod = get_attr_from_name(model, proj_name)
            for p in proj_mod.parameters():
                p.requires_grad = True
            print(f"Unfroze projection module: {proj_name}")
        except Exception as e:
            print("Could not unfreeze projection:", e)

    # Save modified model folder
    os.makedirs(MODEL_OUT, exist_ok=True)
    print("Saving modified model to:", MODEL_OUT)
    # Use save_pretrained - some custom classes support it
    try:
        model.save_pretrained(MODEL_OUT)
        print("Saved model with adapter.")
    except Exception as e:
        print("save_pretrained failed, fallback: torch.save state_dict")
        torch.save(model.state_dict(), os.path.join(MODEL_OUT, "pytorch_model.bin"))
        # also save config/tokenizer if available
        try:
            model.config.save_pretrained(MODEL_OUT)
        except:
            pass
        try:
            tok = AutoTokenizer.from_pretrained(MODEL_SRC, trust_remote_code=True)
            tok.save_pretrained(MODEL_OUT)
        except:
            pass
        print("Fallback save done.")

if __name__ == "__main__":
    main()
