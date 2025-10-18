import numpy as np
import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights                                             # Import all specific weight enums you might use
from torchvision import transforms

out_dir = r"D:\Stephen\Documents\DataScientest\project_cov19\reports\resnet50_16_224_N\streamlit"    #>> folder path where the results shall be stored
image_path = r'C:\Users\Stephen\covid19\7histogram'                                          #>> folder path to the image files 
model_path= r'D:\Stephen\Documents\DataScientest\project_cov19\reports\resnet50_16_224_N\streamlit'    #>> folder path to the model

########### HERE you have to define the NAME of the model that has to be EVALUATED ####################
saved_model_name= 'finetune_train1_resnet50_layer4_on_Train_data_batch32_BEST_57_epochs_layer4_on_Train_data_batch32_BEST_8_epochs.pth'


SAVED_MODEL_PATH= os.path.join(model_path, saved_model_name)                                #>> build the path to the model
print("model path:\n ", SAVED_MODEL_PATH )

# HERE all paths and image names are set --------------------------------------------------------------------------------------
split_type = 'Val'                                                                          #>> decide which type of data set to load
categories = ['COVID', 'Non-COVID', 'Normal']                                               #>> define the categories that shall be used
class_map = {0: 'COVID', 1: 'Non-COVID', 2: 'Normal'}
covid1_image_path= os.path.join(image_path, class_map[0], 'images', split_type) 
noncovid_image_path= os.path.join(image_path, class_map[1], 'images', split_type) 
normal_image_pathj= os.path.join(image_path, class_map[2], 'images', split_type) 

covid_image_to_load= 'covid_496.npy'
noncovid_image_to_load= 'Lung_Opacity-533.npy'
normal_image_to_load= 'Normal (539).npy'

covid1_image= os.path.join(covid1_image_path, covid_image_to_load) 
noncovid_image= os.path.join(noncovid_image_path, noncovid_image_to_load) 
normal_image= os.path.join(normal_image_pathj, normal_image_to_load) 

image_to_evaluate= noncovid_image                                                           #>> this is the variable to store the image that shall be processed

# -----------------------------------------------------------------------------------------------------------------------------------

os.makedirs(out_dir, exist_ok=True)                                                         #>> create streamlit out put path if not existing
device = "cpu"                                                                              #>> set for GPU ="cuda"  or CPU="cpu"                                                                     
model_resolution= 224                                                                       #>> set the resolution of the image resolution that the model needs
NUM_CLASSES= 3
run_mode= 'streamlit'                                                                       #>> set the running mode for this book; 'train1', 'train2', 'eval'

# Load the selected image ---------------------------------------------------------------------------------------------------------
print("image to load: ", image_to_evaluate)
try:
    image_data_np = np.load(image_to_evaluate)                                                  #>> Load the NumPy array and convert it to a PyTorch tensor
    if image_data_np.ndim == 2:                                                                 #>> Handle Grayscale (2D: H x W) images
        image_data_np = np.expand_dims(image_data_np, axis=-1)                                  #>> Add a channel dimension: (H, W) -> (H, W, 1)
  
    if image_data_np.shape[-1] == 1:                                                            #>> Convert to PyTorch's expected format (C x H x W)
        image_data_np = np.transpose(image_data_np, (2, 0, 1))                                  #>> If single channel (H, W, 1), convert to (1, H, W)
        image_data_np = np.repeat(image_data_np, 3, axis=0)                                     #>> Duplicate the single channel to create a 3-channel grayscale image (3, H, W) for resnet50
        
    elif image_data_np.shape[-1] == 3:                                                          #>> If 3 channels (H, W, 3) transpose to (3, H, W)
        image_data_np = np.transpose(image_data_np, (2, 0, 1))

    image_tensor_raw = torch.from_numpy(image_data_np).float().to(device)                       #>> Convert to float tensor and add a batch dimension (1, C, H, W)
except Exception as e:
    print(f"Error loading image at {image_to_evaluate}: {e}")
    exit()


# load the resnet50 model ------------------------------------------------------------------------------------------------------------------------
model = models.resnet50(weights=None)                                                           #>> Reconstruct the base ResNet50 architecture (without weights)
weights = ResNet50_Weights.DEFAULT                                                              #>> load the weights from the original model
IMAGENET_MEAN = weights.transforms().mean                                                       #>> read exactly the mean and std parameters of the ORIGINAL model > never modify
IMAGENET_STD = weights.transforms().std

num_ftrs = model.fc.in_features                                                                 #>> Get the number of features feeding into the last layer of original model
model.fc = nn.Linear(num_ftrs, NUM_CLASSES)                                                     #>> Replace the last linear layer to match your 3 classes
state_dict = torch.load(SAVED_MODEL_PATH, weights_only=True)                                    #>> Load the state dictionary from saved model file
load_info= model.load_state_dict(state_dict)                                                    #>> Load the weights into the model

#  FREEZE THE WHOLE MODEL AFTER LOADING THIS IS CRUCIAL before mode.eval() and model.to(device) !!! ############################################################
for name, param in model.named_parameters():
    param.requires_grad = False 

model.eval()                                                                                    #>> Set the model to evaluation mode for inference (validation, Grad-CAM)
model.to(device)                                                                                #>> Move the model to the selected device
print(f"Successfully loaded {saved_model_name}\n with {weights} weights.")
# ------------------------------------------------------------------------------------------------------------------------------------------------------
#
# resize and normalize the image to the need of the model ----------------------------------------------------------------------------------------------
transform_list = [] 
transform_list.extend([                                                                         #>> Final Fixed Steps (must be applied to ALL Splits: Train, Test, Val)
    transforms.Resize((model_resolution, model_resolution), antialias=True),                    #>> Resize to standard input size of loaded 
    transforms.Lambda(lambda t: torch.clamp(t, 0.0, 1.0)) ])                                    #>> clip all pixel values lower 0 and higher 1    

transform_list.append(transforms.Normalize(mean= IMAGENET_MEAN, std= IMAGENET_STD))             #>> as absolute last image manipulation step apply the model normalization
transform_sequence = transforms.Compose(transform_list)                                         #>> Define the composed transform sequence

image_tensor_transformed= transform_sequence(image_tensor_raw)                                  #>> now the image is prepared
print("image_tensor_transformed :", image_tensor_transformed.shape)
#----------------------------------------------------------------------------------------------------------------------------------------------------------
# 
# feed image to model and predict -----------------------------------------------------------------------------------------------------------------------

def denormalize_image(tensor_img, mean, std):                                                   #>> Denormalization Helper Function back to 0-255
    mean = torch.tensor(mean).view(tensor_img.size(0), 1, 1).to(tensor_img.device)
    std = torch.tensor(std).view(tensor_img.size(0), 1, 1).to(tensor_img.device)
    denorm_img = tensor_img * std + mean                                                        #>> Reverse the normalization: x = x' * std + mean   
    denorm_img = torch.clamp(denorm_img, 0.0, 1.0)                                              #>> Clip to [0, 1] range and transpose to (H, W, C) for plotting    
    return denorm_img.permute(1, 2, 0).squeeze().cpu().numpy()                                  #>> X-ray images are grayscale (3 identical channels), so squeeze to 2D

# Sampling and Plotting Logic -----------------------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 1, figsize=(6, 6))           
with torch.no_grad():
    batched_image= image_tensor_transformed.unsqueeze(0).to(device)
    output= model(batched_image)                                                                #>> Get model output (logits)
    predicted_label_idx = torch.argmax(output, dim=1).item()                                    #>> Get the predicted class index (highest logit)

image_np_2d = denormalize_image(image_tensor_transformed, IMAGENET_MEAN, IMAGENET_STD)          #>> Denormalize the image tensor back to a displayable [0, 1] range

#  ------------------------------------------------------------------------------------------------------------  
path_parts = image_to_evaluate.split(os.sep) 
print("path_parts", path_parts)     
true_class_name = path_parts[-4]                                                                #>> Look up the actual class names
predicted_class_name = class_map.get(predicted_label_idx, 'Unknown')                            #>> read the predicted label

title_color = 'green' if true_class_name == predicted_class_name else 'red'                     #>> set color for the title based on correctness  
title_str = f"True: {true_class_name}\nPred: {predicted_class_name}"                            #>> Create the title string

ax.imshow(image_np_2d, cmap='gray')
ax.axis('off') 
ax.set_title(title_str, fontsize=10, color=title_color)                                         #>> Set the custom title for the specific image

    
plt.tight_layout()
plot_filename= os.path.join(out_dir, f"{run_mode}_prediction.png")
plt.savefig(plot_filename, bbox_inches="tight", dpi=150)
print(f" Image assembly plot saved as: \n {plot_filename}")
plt.show();
plt.close()










