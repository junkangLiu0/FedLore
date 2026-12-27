import torch
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer
from functools import partial


VIT_CONFIGS = {
    # ViT-Tiny/4 for CIFAR
    "tiny": {
        "embed_dim": 192,
        "depth": 6,
        "num_heads": 3,
        "mlp_ratio": 4.0,
    },

    # ViT-Small/4 for CIFAR
    "small": {
        "embed_dim": 384,
        "depth": 12,
        "num_heads": 6,
        "mlp_ratio": 4.0,
    },

    # ViT-Base/4 for CIFAR
    "base": {
        "embed_dim": 768,
        "depth": 12,
        "num_heads": 12,
        "mlp_ratio": 4.0,
    },

    # ViT-Large/4 for CIFAR
    "large": {
        "embed_dim": 1024,
        "depth": 24,
        "num_heads": 16,
        "mlp_ratio": 4.0,
    },
}


class ViT(VisionTransformer):
    """
    CIFAR-friendly Vision Transformer.

    CIFAR-10 / CIFAR-100 图像是 32x32。
    推荐 patch_size=4，这样 token 数是 8x8=64。
    如果用 patch_size=16，token 数只有 2x2=4，不适合从零训练。
    """

    def __init__(
        self,
        img_size=32,
        patch_size=4,
        num_classes=100,
        model_size="tiny",
        depth=None,
        embed_dim=None,
        num_heads=None,
        mlp_ratio=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        **kwargs,
    ):
        model_size = model_size.lower()

        if model_size not in VIT_CONFIGS:
            raise ValueError(
                f"Unsupported model_size={model_size}. "
                f"Please choose from {list(VIT_CONFIGS.keys())}."
            )

        cfg = VIT_CONFIGS[model_size]

        # 如果外部显式传入 depth / embed_dim / num_heads / mlp_ratio，则优先使用外部传入值
        final_depth = cfg["depth"] if depth is None else depth
        final_embed_dim = cfg["embed_dim"] if embed_dim is None else embed_dim
        final_num_heads = cfg["num_heads"] if num_heads is None else num_heads
        final_mlp_ratio = cfg["mlp_ratio"] if mlp_ratio is None else mlp_ratio

        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=3,
            num_classes=num_classes,
            embed_dim=final_embed_dim,
            depth=final_depth,
            num_heads=final_num_heads,
            mlp_ratio=final_mlp_ratio,
            qkv_bias=True,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            **kwargs,
        )

        self.model_size = model_size
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def get_weights(self):
        return {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
        }

    def set_weights(self, weights):
        self.load_state_dict(weights)

    def get_gradients(self):
        grads = []
        for p in self.parameters():
            grad = None if p.grad is None else p.grad.detach().cpu().numpy()
            grads.append(grad)
        return grads

    def set_gradients(self, gradients):
        for g, p in zip(gradients, self.parameters()):
            if g is not None:
                grad_tensor = torch.as_tensor(
                    g,
                    dtype=p.dtype,
                    device=p.device,
                )
                if p.grad is None:
                    p.grad = grad_tensor.clone()
                else:
                    p.grad.detach().copy_(grad_tensor)


def ViTForCIFAR(
    pretrained=False,
    num_classes=100,
    img_size=32,
    patch_size=4,
    model_size="tiny",
    depth=None,
    drop_rate=0.0,
    attn_drop_rate=0.0,
    drop_path_rate=0.0,
    **kwargs,
):
    """
    通用 CIFAR ViT 构造函数。

    默认是 ViT-Tiny/4。
    可通过 model_size 选择：
        model_size="tiny"
        model_size="small"
        model_size="base"
        model_size="large"
    """

    if pretrained:
        print(
            "[Warning] pretrained=True is ignored in ViTForCIFAR. "
            "This CIFAR ViT is initialized from scratch."
        )

    model = ViT(
        num_classes=num_classes,
        img_size=img_size,
        patch_size=patch_size,
        model_size=model_size,
        depth=depth,
        drop_rate=drop_rate,
        attn_drop_rate=attn_drop_rate,
        drop_path_rate=drop_path_rate,
        **kwargs,
    )

    return model


def ViTTinyForCIFAR(
    pretrained=False,
    num_classes=100,
    img_size=32,
    patch_size=4,
    depth=None,
    **kwargs,
):
    return ViTForCIFAR(
        pretrained=pretrained,
        num_classes=num_classes,
        img_size=img_size,
        patch_size=patch_size,
        model_size="tiny",
        depth=depth,
        **kwargs,
    )


def ViTSmallForCIFAR(
    pretrained=False,
    num_classes=100,
    img_size=32,
    patch_size=4,
    depth=None,
    **kwargs,
):
    return ViTForCIFAR(
        pretrained=pretrained,
        num_classes=num_classes,
        img_size=img_size,
        patch_size=patch_size,
        model_size="small",
        depth=depth,
        **kwargs,
    )


def ViTBaseForCIFAR(
    pretrained=False,
    num_classes=100,
    img_size=32,
    patch_size=4,
    depth=None,
    **kwargs,
):
    return ViTForCIFAR(
        pretrained=pretrained,
        num_classes=num_classes,
        img_size=img_size,
        patch_size=patch_size,
        model_size="base",
        depth=depth,
        **kwargs,
    )


def ViTLargeForCIFAR(
    pretrained=False,
    num_classes=100,
    img_size=32,
    patch_size=4,
    depth=None,
    **kwargs,
):
    return ViTForCIFAR(
        pretrained=pretrained,
        num_classes=num_classes,
        img_size=img_size,
        patch_size=patch_size,
        model_size="large",
        depth=depth,
        **kwargs,
    )