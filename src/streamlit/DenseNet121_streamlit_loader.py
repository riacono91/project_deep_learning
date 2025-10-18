# Timing and scientific imports
import time
import numpy as np
import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights                                             # Import all specific weight enums you might use
from torchvision import transforms
from pathlib import Path
import cv2
import torchxrayvision as xrv
# Use paths relative to the repository/script location
BASE_DIR = Path(__file__).resolve().parents[2]   # up two levels from src/streamlit -> project root

out_dir = str(BASE_DIR / "notebooks" / "Pytorch_DenseNet121_Rita" / "Results" / "streamlit")  # relative output folder
image_path = str(BASE_DIR / 'data' / 'processed' / '7histogram')                        # relative image folder
model_path = str(BASE_DIR / "notebooks" / "Pytorch_DenseNet121_Rita" / "Results") # relative model folder

########### HERE you have to define the NAME of the model that has to be EVALUATED ####################
saved_model_name= 'densenet121_v2.pt'


SAVED_MODEL_PATH= os.path.join(model_path, saved_model_name)                                #>> build the path to the model
print("model path:\n ", SAVED_MODEL_PATH )

# HERE all paths and image names are set --------------------------------------------------------------------------------------
split_type = 'Test'                                                                          #>> decide which type of data set to load
categories = ['COVID', 'Non-COVID', 'Normal']                                               #>> define the categories that shall be used
class_map = {0: 'COVID', 1: 'Non-COVID', 2: 'Normal'}
covid1_image_path= os.path.join(image_path, class_map[0], 'images', split_type) 
noncovid_image_path= os.path.join(image_path, class_map[1], 'images', split_type) 
normal_image_pathj= os.path.join(image_path, class_map[2], 'images', split_type) 

covid_image_to_load= 'covid_493.npy'
noncovid_image_to_load= 'Lung_Opacity-532.npy'
normal_image_to_load= 'Normal (520).npy'

covid1_image= os.path.join(covid1_image_path, covid_image_to_load) 
noncovid_image= os.path.join(noncovid_image_path, noncovid_image_to_load) 
normal_image= os.path.join(normal_image_pathj, normal_image_to_load) 

image_to_evaluate= covid1_image                                                           #>> this is the variable to store the image that shall be processed

# -----------------------------------------------------------------------------------------------------------------------------------

os.makedirs(out_dir, exist_ok=True)                                                         #>> create streamlit out put path if not existing
device = "cpu"                                                                              #>> set for GPU ="cuda"  or CPU="cpu"                                                                     
model_resolution= 224                                                                       #>> set the resolution of the image resolution that the model needs
NUM_CLASSES= 3
run_mode= 'streamlit'                                                                       #>> set the running mode for this book; 'train1', 'train2', 'eval'

# Load the selected image ---------------------------------------------------------------------------------------------------------
print("image to load: ", image_to_evaluate)
# Start timing the whole script
script_start_time = time.time()
try:
    image_data_np = np.load(image_to_evaluate)                                                  #>> Load the NumPy array and convert it to a PyTorch tensor
    if image_data_np.ndim == 3:                                                                 #>> If 3D array, take first channel
        image_data_np = image_data_np[..., 0]
    # Resize and normalize as in post_training_analysis.py
    image_data_np = cv2.resize(image_data_np, (224, 224))                                      #>> Resize to DenseNet input size
    image_data_np = np.clip(image_data_np, 0, 1)                                               #>> Ensure values in [0,1]
    # Convert to tensor with correct shape
    tensor = torch.from_numpy(image_data_np).unsqueeze(0).unsqueeze(0).float()                 #>> Add batch and channel dims
    tensor = tensor * 2048.0 - 1024.0                                                          #>> Apply same normalization as training
    image_tensor_raw = tensor.to(device)                                                        #>> Move to device
except Exception as e:
    print(f"Error loading image at {image_to_evaluate}: {e}")
    exit()

# load the densenet121 model ------------------------------------------------------------------------------------------------------------------------
print("🚀 Loading model from:", SAVED_MODEL_PATH)
model = xrv.models.DenseNet(weights="densenet121-res224-all")                                  #>> Load pretrained DenseNet
model.op_threshs = None                                                                        #>> Disable default thresholds
model.classifier = nn.Linear(model.classifier.in_features, len(categories))                    #>> Replace classifier for our classes
model.load_state_dict(torch.load(SAVED_MODEL_PATH, map_location=device))                       #>> Load our trained weights

#  FREEZE THE WHOLE MODEL AFTER LOADING THIS IS CRUCIAL before mode.eval() and model.to(device) !!! 
for name, param in model.named_parameters():
    param.requires_grad = False 

model.eval()                                                                                   #>> Set to evaluation mode
model = model.to(device)                                                                       #>> Move to device
print("✅ Model loaded on", device)
# ------------------------------------------------------------------------------------------------------------------------------------------------------
#
# Model Prediction and Visualization Section ------------------------------------------------------------------------------------------------------
# This section handles:
# 1. Making predictions using the loaded DenseNet model
# 2. Processing the model's output to get class predictions
# 3. Converting and denormalizing the image for visualization
# 4. Creating a clear visualization with prediction results

def denormalize_image(tensor_img, mean, std):
    """
    Helper function to denormalize an image tensor for visualization.
    
    Args:
        tensor_img: Input tensor image
        mean: Mean values for denormalization
        std: Standard deviation values for denormalization
    
    Returns:
        Denormalized numpy array suitable for plotting
    """
    mean = torch.tensor(mean).view(tensor_img.size(0), 1, 1).to(tensor_img.device)
    std = torch.tensor(std).view(tensor_img.size(0), 1, 1).to(tensor_img.device)
    denorm_img = tensor_img * std + mean                                                       # Reverse the normalization
    denorm_img = torch.clamp(denorm_img, 0.0, 1.0)                                            # Ensure values are in [0,1] range
    return denorm_img.permute(1, 2, 0).squeeze().cpu().numpy()                                # Convert to numpy and remove extra dimensions

# Create figure for visualization
fig, ax = plt.subplots(1, 1, figsize=(6, 6))           


# Get model prediction and measure prediction time
pred_start_time = time.time()
with torch.no_grad():                                                                         # Disable gradient calculation for inference
    output = model(image_tensor_raw)                                                          # Forward pass through the model
    predicted_label_idx = torch.argmax(output, dim=1).item()                                 # Get the predicted class index
pred_end_time = time.time()
print(f"Prediction time: {pred_end_time - pred_start_time:.4f} seconds")

# Prepare image for display by denormalizing from DenseNet's [-1024, 1024] range back to [0, 1]
image_np_2d = (image_tensor_raw.squeeze().cpu().numpy() + 1024.0) / 2048.0                  # Convert from model's scale to display scale

# Determine true and predicted classes ----------------------------------------------------------------------------
# Extract the true class from the image path and get the predicted class from the model output
path_parts = image_to_evaluate.split(os.sep) 
print("path_parts", path_parts)     
true_class_name = path_parts[-4]                                                              # Get true class from folder structure
predicted_class_name = class_map.get(predicted_label_idx, 'Unknown')                          # Map predicted index to class name

# Visualization settings
title_color = 'green' if true_class_name == predicted_class_name else 'red'                   # Green for correct predictions, red for incorrect
title_str = f"True: {true_class_name}\nPred: {predicted_class_name}"                         # Create title showing true and predicted classes

# Create and save the visualization
ax.imshow(image_np_2d, cmap='gray')                                                          # Display the X-ray image in grayscale
ax.axis('off')                                                                               # Hide axes for cleaner visualization
ax.set_title(title_str, fontsize=10, color=title_color)                                      # Add the prediction results as title

# Finalize and save the plot
plt.tight_layout()
plot_filename = os.path.join(out_dir, f"{run_mode}_prediction.png")                          # Create output filename
plt.savefig(plot_filename, bbox_inches="tight", dpi=150)                                     # Save high-quality figure
print(f" Image assembly plot saved as: \n {plot_filename}")
plt.show()
plt.close()                                                                                  # Clean up matplotlib resources

# Print total script execution time
script_end_time = time.time()
print(f"Total script execution time: {script_end_time - script_start_time:.4f} seconds")










