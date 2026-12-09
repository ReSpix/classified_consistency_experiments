import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from huggingface_hub import hf_hub_download
from torch import nn
from torchvision import models


def build_model(
    arch: str = "resnet50", num_classes: int = 2, pretrained: bool = True
) -> nn.Module:
    """Build a transfer-learning model with a fresh classification head.

    The backbone starts fully frozen (requires_grad=False everywhere);
    src/train.py selectively unfreezes the last block for Phase 2
    fine-tuning.
    """
    if arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        for p in model.parameters():
            p.requires_grad = False
        model.fc = nn.Sequential(  # pyright: ignore[reportAttributeAccessIssue]
            nn.Dropout(0.3),
            nn.Linear(model.fc.in_features, num_classes),
        )
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        for p in model.parameters():
            p.requires_grad = False
        assert isinstance(model.classifier[1].in_features, int)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(
            f"Unknown architecture: {arch!r}. Supported: resnet50, efficientnet_b0"
        )

    return model


TARGET_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess(image_bgr: np.ndarray) -> np.ndarray:
    """Deterministic preprocessing shared by training, evaluation and serving.

    Same input -> same output, always. No randomness anywhere in this
    function (augmentation lives in src/dataset.py and is applied only
    to the training split, strictly after this step).

    Args:
        image_bgr: raw image as loaded by cv2.imread / cv2.imdecode,
            shape (H, W, 3), dtype uint8, channel order BGR.

    Returns:
        RGB uint8 array of shape (224, 224, 3).
    """

    def _apply_clahe(image_rgb: np.ndarray) -> np.ndarray:
        """Apply CLAHE to the L channel in LAB space for local contrast.

        Claim photos are shot on phones under wildly inconsistent lighting;
        CLAHE normalizes that variability without blowing out color channels
        the way a naive global histogram equalization would.
        """
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        l_channel, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_channel)
        lab_eq = cv2.merge((l_eq, a, b))
        return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)

    def letterbox_box(
        height: int, width: int, size: int = TARGET_SIZE
    ) -> tuple[int, int, int, int]:
        """Return (top, left, content_h, content_w) of the image inside the letterbox.

        Exposed so downstream consumers (e.g. the classical baseline's
        color and edge statistics) can exclude the constant padding without
        re-deriving the resize arithmetic.
        """
        scale = size / max(height, width)
        content_h, content_w = (
            max(1, round(height * scale)),
            max(1, round(width * scale)),
        )
        return (size - content_h) // 2, (size - content_w) // 2, content_h, content_w

    def _resize_with_padding(image: np.ndarray, size: int) -> np.ndarray:
        """Resize keeping aspect ratio, then letterbox-pad to a (size x size) square.

        Preserving aspect ratio matters here specifically because a stretched
        dent no longer looks like a dent — distorting geometry would corrupt
        the exact visual signal the model is trained to detect.
        """
        h, w = image.shape[:2]
        top, left, new_h, new_w = letterbox_box(h, w, size)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

        bottom = size - new_h - top
        right = size - new_w - left
        return cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = _resize_with_padding(image_rgb, TARGET_SIZE)
    image_rgb = cv2.bilateralFilter(image_rgb, d=5, sigmaColor=50, sigmaSpace=5)
    image_rgb = _apply_clahe(image_rgb)
    return image_rgb


eval_transform = A.Compose(
    [
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ]
)

checkpoint_path = hf_hub_download(
    repo_id="PinheiroDataworks/claimsight-damage-detection",
    filename="best_resnet50.pt",
)
model = build_model("resnet50", pretrained=False)
model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
model.eval()

LABELS = ["Damaged", "Clean"]


def predict_damage_probs(image: np.ndarray) -> np.ndarray:
    image_rgb = preprocess(image)
    tensor = eval_transform(image=image_rgb)["image"].unsqueeze(0)
    probs = torch.softmax(model(tensor), dim=1).squeeze()
    return probs.detach().numpy()


def predict_is_damaged(image: np.ndarray) -> bool:
    return np.argmax(predict_damage_probs(image)) == 1
