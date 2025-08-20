import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from PIL import Image
import io

# Set the page configuration
st.set_page_config(layout="wide", page_title="Neural Style Transfer")

# --- Model and Preprocessing ---

# Use a caching decorator to load the model only once
@st.cache_resource
def load_model():
    """Loads the pre-trained VGG19 model and sets it to evaluation mode."""
    # We use the features part of VGG19, as we don't need the final classifier.
    vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
    # Freeze the model parameters as we are not training the network itself
    for param in vgg.parameters():
        param.requires_grad_(False)
    return vgg

# Image transformations
def get_image_transform():
    """Defines the transformations to apply to the images."""
    return transforms.Compose([
        transforms.Resize(300),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def postprocess_image(tensor):
    """Converts a tensor back to a PIL Image for display."""
    image = tensor.clone().detach()
    image = image.squeeze(0)
    # Denormalize
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image * std + mean
    image = image.clamp(0, 1)
    return transforms.ToPILImage()(image)

# --- Style Transfer Logic ---

def get_features(image, model, layers=None):
    """Extracts features from the intermediate layers of the model."""
    if layers is None:
        layers = {'0': 'conv1_1', '5': 'conv2_1', '10': 'conv3_1', '19': 'conv4_1', '28': 'conv5_1'} # conv layers for style
    
    features = {}
    x = image
    for name, layer in model._modules.items():
        x = layer(x)
        if name in layers:
            features[layers[name]] = x
    return features

def gram_matrix(tensor):
    """Calculates the Gram Matrix of a given tensor."""
    _, d, h, w = tensor.size()
    tensor = tensor.view(d, h * w)
    gram = torch.mm(tensor, tensor.t())
    return gram

def run_style_transfer(content_image, style_image, model, steps, style_weight):
    """The main style transfer loop."""
    # Get content and style features
    content_features = get_features(content_image, model)
    style_features = get_features(style_image, model)
    
    # Calculate style gram matrices
    style_grams = {layer: gram_matrix(style_features[layer]) for layer in style_features}
    
    # Initialize the target image as a clone of the content image
    target = content_image.clone().requires_grad_(True)
    
    # Use a good optimizer
    optimizer = optim.Adam([target], lr=0.03)
    
    # Progress bar for the UI
    progress_bar = st.progress(0, text="Optimizing image...")

    for step in range(1, steps + 1):
        # Get features of the current target image
        target_features = get_features(target, model)
        
        # Calculate content loss
        content_loss = torch.mean((target_features['conv4_1'] - content_features['conv4_1'])**2)
        
        # Calculate style loss
        style_loss = 0
        for layer in style_grams:
            target_feature = target_features[layer]
            target_gram = gram_matrix(target_feature)
            _, d, h, w = target_feature.shape
            layer_style_loss = torch.mean((target_gram - style_grams[layer])**2)
            style_loss += layer_style_loss / (d * h * w)
        
        # Calculate total loss
        total_loss = content_loss + (style_weight * style_loss)
        
        # Update the target image
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # Update progress bar
        progress_bar.progress(step / steps, text=f"Step {step}/{steps} | Loss: {total_loss.item():.2f}")
        
    return target

# --- Main App ---
st.title("Neural Style Transfer 🎨")
st.write("Upload a content image and a style image, and the AI will create a new image in the style of the second.")

# Load the model
vgg_model = load_model()

# --- User Interface ---
col1, col2 = st.columns(2)

with col1:
    st.header("Content Image")
    content_file = st.file_uploader("Upload your content image", type=["jpg", "jpeg", "png"])
    if content_file:
        content_pil = Image.open(content_file).convert("RGB")
        st.image(content_pil, caption="Content Image", use_column_width=True)

with col2:
    st.header("Style Image")
    style_file = st.file_uploader("Upload your style image", type=["jpg", "jpeg", "png"])
    if style_file:
        style_pil = Image.open(style_file).convert("RGB")
        st.image(style_pil, caption="Style Image", use_column_width=True)

# --- Style Transfer Controls ---
st.header("Settings")
steps = st.slider("Number of optimization steps:", 100, 1000, 300, 50)
style_weight = st.slider("Style weight:", 1000, 1000000, 100000, 1000)

if st.button("Generate Masterpiece"):
    if content_file and style_file:
        with st.spinner("Preparing images..."):
            transform = get_image_transform()
            content_tensor = transform(content_pil).unsqueeze(0)
            style_tensor = transform(style_pil).unsqueeze(0)

        # Run the main process
        output_tensor = run_style_transfer(content_tensor, style_tensor, vgg_model, steps, style_weight)
        
        # Convert the output tensor to a displayable image
        output_image = postprocess_image(output_tensor)
        
        st.header("Result")
        st.image(output_image, caption="Generated Image", use_column_width=True)
        
        # Add a download button
        buf = io.BytesIO()
        output_image.save(buf, format="PNG")
        byte_im = buf.getvalue()
        st.download_button(label="Download Image", data=byte_im, file_name="styled_image.png", mime="image/png")
    else:
        st.warning("Please upload both a content and a style image.")
