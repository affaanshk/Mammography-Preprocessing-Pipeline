# pectoral_suppression.py
import torch
import torch.nn as nn
from torchvision import models
import numpy as np
import cv2


class UNetResNet18(nn.Module):
    """U-Net with the same ResNet-18 encoder/decoder definition as the segmentation repo."""
    def __init__(self, n_classes=3, pretrained=False):
        super().__init__()
        resnet = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained else None
        )
        base_layers = list(resnet.children())
        self.layer0 = nn.Sequential(*base_layers[:3])
        self.layer1 = nn.Sequential(*base_layers[3:5])
        self.layer2 = base_layers[5]
        self.layer3 = base_layers[6]
        self.layer4 = base_layers[7]
        self.up4 = self._up_block(512, 256)
        self.up3 = self._up_block(256 + 256, 128)
        self.up2 = self._up_block(128 + 128, 64)
        self.up1 = self._up_block(64 + 64, 32)
        self.up0 = self._up_block(32, 16)
        self.final = nn.Conv2d(16, n_classes, kernel_size=1)

    @staticmethod
    def _up_block(in_ch, out_ch):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x0 = self.layer0(x)
        x1 = self.layer1(x0)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        d4 = self.up4(x4)
        d3 = self.up3(torch.cat([d4, x3], dim=1))
        d2 = self.up2(torch.cat([d3, x2], dim=1))
        d1 = self.up1(torch.cat([d2, x1], dim=1))
        d0 = self.up0(d1)
        return torch.sigmoid(self.final(d0))


class PectoralRemover:
    def __init__(self, model_path, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = UNetResNet18(n_classes=3).to(self.device)
        checkpoint = torch.load(model_path, map_location=self.device)
        state_dict = checkpoint.get("model_state", checkpoint.get("state_dict", checkpoint))
        if not isinstance(state_dict, dict):
            raise TypeError("Checkpoint must contain a state-dict mapping.")
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    def _postprocess_mask(self, mask, kernel_size=5):
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        mask_bin = (np.asarray(mask) > 0).astype(np.uint8)
        if not mask_bin.any():
            return mask_bin
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        mask_bin = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, kernel)
        mask_bin = cv2.morphologyEx(mask_bin, cv2.MORPH_OPEN, kernel)
        return cv2.medianBlur(mask_bin, kernel_size)

    def predict_mask(self, img_gray):
        orig_h, orig_w = img_gray.shape[:2]
        img_resized = cv2.resize(img_gray, (256, 256))
        tensor = torch.from_numpy(img_resized.astype(np.float32) / 255.0)
        tensor = tensor.unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            probabilities = self.model(tensor)[0].cpu().numpy()
            pred = np.argmax(probabilities, axis=0).astype(np.uint8)

        return cv2.resize(pred, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    def remove_pectoral(self, img_gray, pred_mask):
        mask = (pred_mask == 1).astype(np.uint8)
        refined_mask = self._postprocess_mask(mask)
        cleaned = img_gray.copy()
        cleaned[refined_mask > 0] = 0
        return cleaned, refined_mask

    def remove_pectoral_from_image(self, img_path):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not load image at {img_path}")
        pred_mask = self.predict_mask(img)
        cleaned, final_mask = self.remove_pectoral(img, pred_mask)
        return img, final_mask, cleaned
