import torch
import torch.nn as nn
import timm

MODEL_ID = (
    "local-dir:../models/"
    "mobilenetv4_conv_aa_large.dbv4-full"
)

model = timm.create_model(
    MODEL_ID,
    pretrained = True,
)
class AnimeBrain(nn.Module):
    def __init__(self,num_characters,pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            MODEL_ID,
            pretrained = pretrained
        )
        self.feature_dim = (
            self.backbone
            .get_classifier()
            .in_features
        )
        self.backbone.reset_classifier(0)
        self.character_head = nn.Linear(
            self.feature_dim,
            num_characters,
        )
    def forward(self,x):
        features = self.backbone(x)
        logits = self.character_head(features)
        return logits

if __name__ == "__main__":
    model = AnimeBrain(num_characters = 5)
    model.eval()
    images = torch.randn(2,3,448,448)
    with torch.no_grad():
        output = model(images)
    print(output.shape)
