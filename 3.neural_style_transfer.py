"""
Task 3: Neural Style Transfer
-----------------------------
This script applies artistic style from one image (style image) to another (content image).
Input: Content image and Style image
Output: Stylized image
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image

# ------------------- HELPER FUNCTIONS -------------------

def image_loader(image_name, imsize=512):
    """
    Load and preprocess image for neural style transfer.
    """
    loader = transforms.Compose([
        transforms.Resize((imsize, imsize)),
        transforms.ToTensor()
    ])
    image = Image.open(image_name)
    image = loader(image).unsqueeze(0)
    return image.to(device, torch.float)

def im_convert(tensor):
    """
    Convert tensor to displayable image format.
    """
    image = tensor.to("cpu").clone().detach()
    image = image.squeeze(0)
    image = transforms.ToPILImage()(image)
    return image

# ------------------- MAIN SCRIPT -------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load content and style images (replace with your paths)
content_img_path = "content.jpg"
style_img_path = "style.jpg"

content_img = image_loader(content_img_path)
style_img = image_loader(style_img_path)

assert content_img.size() == style_img.size(), "Images must be the same size."

# Load pretrained VGG19 model
cnn = models.vgg19(pretrained=True).features.to(device).eval()

# Content and style weights
content_weight = 1e4
style_weight = 1e2

# Initialize target as a copy of content image
target = content_img.clone().requires_grad_(True)

optimizer = optim.Adam([target], lr=0.003)

# Loss functions
mse_loss = nn.MSELoss()

# Extract features
def get_features(image, model):
    layers = {
        '0': 'conv1_1',
        '5': 'conv2_1',
        '10': 'conv3_1',
        '19': 'conv4_1',
        '21': 'conv4_2',
        '28': 'conv5_1'
    }
    features = {}
    x = image
    for name, layer in model._modules.items():
        x = layer(x)
        if name in layers:
            features[layers[name]] = x
    return features

# Gram matrix for style representation
def gram_matrix(tensor):
    _, d, h, w = tensor.size()
    tensor = tensor.view(d, h * w)
    gram = torch.mm(tensor, tensor.t())
    return gram

# Features for content and style
content_features = get_features(content_img, cnn)
style_features = get_features(style_img, cnn)
style_grams = {layer: gram_matrix(style_features[layer]) for layer in style_features}

# ------------------- TRAINING LOOP -------------------

steps = 300
for step in range(1, steps+1):
    target_features = get_features(target, cnn)
    
    # Content loss
    content_loss = mse_loss(target_features['conv4_2'], content_features['conv4_2'])
    
    # Style loss
    style_loss = 0
    for layer in style_features:
        target_feature = target_features[layer]
        target_gram = gram_matrix(target_feature)
        style_gram = style_grams[layer]
        layer_style_loss = mse_loss(target_gram, style_gram)
        style_loss += layer_style_loss
    
    total_loss = content_weight * content_loss + style_weight * style_loss
    
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    
    if step % 50 == 0:
        print(f"Step [{step}/{steps}] Total loss: {total_loss.item():.4f}")

# Save and show final image
final_image = im_convert(target)
final_image.save("stylized_output.jpg")
print("Neural style transfer complete. Saved as stylized_output.jpg")
