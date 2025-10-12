# in this python file are all function "externalized" from the Jupyter books, that hinder the book to allow multiprocessing
import numpy as np
import matplotlib.pyplot as plt
import glob
import os

from sklearn.metrics import accuracy_score

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchinfo import summary

#
def clip_to_one(img):                                                                           #>>  Clips the pixel values to the range [0.0, 1.0]
    return torch.clamp(img, 0.0, 1.0)

#
def get_preprocessing_transforms(target_size= 256, augment= False, mean_vals= None, std_vals= None):       #>> Defines the necessary transform chain for the flattened 256x256 grayscale data
    normalize_mean = mean_vals if mean_vals is not None else [0.485, 0.456, 0.406]
    normalize_std = std_vals if std_vals is not None else [0.229, 0.224, 0.225]
    
    transform_list = [] 
    if augment:                                                                                 #>> if augmentation is wanted
        transform_list.extend([                                                                 #>> Data Augmentation (Applied ONLY to Training Data)
            
            #transforms.Lambda(lambda img: torch.clamp(img, 0.0, 1.0)),                          #>> clip the color range to 0-1  for ColorJitter is very sensitive if range is higher or lower
            transforms.ColorJitter(brightness=0.15, contrast=0.15),                             #>> Random contrast and brightness adjustments (X-ray specific)            
            transforms.Lambda(clip_to_one),                                                     #>> clip the color range to 0-1  for ColorJitter is very sensitive if range is higher or lower
            transforms.RandomAffine(                                                            #>> Random rotation and minor scaling/translation
                degrees=10,                                                                     # Rotate by +/- 10 degrees
                translate=(0.05, 0.05),                                                         # Translate by +/- 5%
                scale=(0.95, 1.05),                                                             # Scale by 95% to 105%
                fill= 0.5                                                                       #>> Use 0.5 for gray background fill
            ),
     
            transforms.RandomHorizontalFlip(p=0.5),                                             #>> Random flipping (safe for chest X-rays)   
            # transforms.RandomPerspective(distortion_scale=0.1, p=0.5),                        #>> Perspective: Small distortion can improve robustness
        ])

    transform_list.extend([                                                                     #>> Final Fixed Steps (must be applied to ALL Splits: Train, Test, Val)
        transforms.Resize((target_size, target_size), antialias=True),                          #>> Resize to standard input size of loaded 
        #transforms.Lambda(lambda img: torch.clamp(img, 0.0, 1.0)),                              #>> clip all pixel values lower 0 and higher 1
        transforms.Lambda(clip_to_one),                                                         #>> clip all pixel values lower 0 and higher 1
    ])
    transform_list.append(
        transforms.Normalize(mean= normalize_mean, std= normalize_std)                          #>> as absolute last image manipulation step apply the resnet50 normalization
    )
    return transforms.Compose(transform_list)


#
#>> Define a function to show some of the loaded images. ATTENTION this works with 2 dimensional images only.  NOT with flattened ones
def show_images_fixed(dataloader= None, classes= None, output_dir= None, plot_info= None, save_name= None):    
    #
    # Plots a batch of images by dynamically scaling its contrast,    # 
    # The incoming image data is still a 3-channel pytorch tensor (C, H, W)
    # 
    
    for images, labels in dataloader:
        fig, axes = plt.subplots(1, 6, figsize=(16, 3))
        
        for i, img in enumerate(images[:6]):
            shape1= img.shape                                                                               #>> shape is (C, H, W)
            img_plot = img.permute(1, 2, 0).numpy()                                                         #>> convert the RGB image to a numpy file without clipping
            single_channel_img = img_plot[..., 0]                                                           #>> Extract single channel
            
            min_val = np.min(single_channel_img)                                                            #>> Use Dynamic VMIN/VMAX for guaranteed best possible contrast
            max_val = np.max(single_channel_img)

            axes[i].imshow(
                single_channel_img, 
                cmap='gray',
                vmin= min_val,                                                                                  # Force the minimum to be black
                vmax= max_val                                                                                   # Force the maximum to be white
            )
            
            axes[i].set_title(classes[labels[i].item()])
            #axes[i].axis('off')

        model_info= ( f"{plot_info}\n image shape: {shape1}")                                                   #>> create the suptitle for the plot
               
        plt.suptitle(model_info, fontsize=16, y=1.02)                                                           # y=1.02 ensures title is slightly above the subplots
        plt.tight_layout(rect=[0, 0, 1, 0.95])                                                                  # Adjust layout to ensure suptitle fits without overlapping
        plot_filename1= os.path.join(output_dir, save_name)
        plt.savefig(plot_filename1, bbox_inches="tight", dpi=150)
        plt.show();
        plt.close()
        break



class NumPyDataset(Dataset):
    #
    #  Memory-efficient Custom PyTorch Dataset class for loading single 256x256 .npy files on demand.
    #
    def __init__(self, data_path, categories, split_type, transform=None):
        self.file_paths = []
        self.labels = []
        self.transform = transform
        self.class_to_idx = {cls: i for i, cls in enumerate(categories)}
        
        print(f"Collecting paths for {split_type} data from {data_path}...")

        for category in categories:                                                                     #>> Walk the directory to collect all file paths and assign labels
            class_index = self.class_to_idx[category]
            
            search_path = os.path.join(data_path, category, 'images', split_type, '*.npy')              #>> base_path / category / split_type / file.npy

            paths = glob.glob(search_path)                                                              #>> glob to find all individual .npy image files
            
            if paths:
                self.file_paths.extend(paths)
                self.labels.extend([class_index] * len(paths))
                print(f"  Found {len(paths)} samples for {category}.")
            else:
                print(f"  ⚠️ No files found in the assumed path: {search_path}")

        if not self.file_paths:
            print(" ⚠️ No image files were successfully linked. Check path and structure.")
        else:
            print(f" ✅ Total samples collected: {len(self.file_paths)}")

    def __len__(self):
        """Returns the total number of samples (file paths) in the dataset."""
        return len(self.file_paths)

    def __getitem__(self, idx):
        
        image_np = np.load(self.file_paths[idx])                                            #>> Load data from disk (float32, shape (256, 256))
        label = self.labels[idx] 

        image_float = image_np.astype(np.float32)                                           #>> Ensure it's a 2D array and correct dtype (float32)
        if image_float.max() > 1.1:                                                         #>> check if the image is already normalized with a tiny safety margin
            print(f" ⚠️ something is wrong with the image data! Image at index {idx} has max pixel value {image_float.max():.2f}, normalizing to [0, 1].")
            image_float /= 255.0                                                            #>> normalize the image from 0 to 1.0 IF NOT ALREADY DONE

        image_tensor = torch.from_numpy(image_float).unsqueeze(0)                           #>> Convert to PyTorch Tensor: (H, W) -> (C=1, H, W)(256, 256) -> (1, 256, 256) 

        image_tensor = image_tensor.repeat(3, 1, 1)                                         #>> Grayscale to RGB: (1, H, W) -> (3, H, W)

        if self.transform:                                                                  #>> Apply the torchvision transforms (Resize, Augmentations, Normalize)
            image_tensor = self.transform(image_tensor)
            
        return image_tensor, label
    
#
# Create the evaluation function for model evaluation
def evaluate(dataloader1= None, criterion1= None, model1= None, device1= None):
    # Pass the model for evaluation
    model1.eval()
    loss_val_total = 0
    predictions, true_vals = [], []
    for batch in dataloader1:
        X_batch, y_batch = batch
        X_batch = X_batch.to(device1)
        y_batch = y_batch.to(device1)
        with torch.no_grad():                                                           #>> NO gradient update
            y_pred = model1(X_batch)                                                    #>> Model prediction for a given batch
        loss = criterion1(y_pred, y_batch)                                              #>> the loss function
        loss_val_total += loss.item()                                                   #>> Accumulate loss function of all data batches
        predictions.extend(y_pred.detach().cpu().numpy())                               #>>  Save predictions to use them later 
        true_vals.extend(y_batch.cpu().numpy())                                         #>> Save the real values ​​to use them later

    loss_val_avg = loss_val_total / len(dataloader1)                                    #>> average Loss of the val dataset
    predictions = np.array(predictions)                                                 #>> store the predictions for all 3 channels in numpy array    
    predictions = np.argmax(predictions, axis=1)                                        #>> extract the class label with the highest prediction  
    true_vals = np.array(true_vals)                                                     #>> store true values in numpy array    

    return {                                                                            #>> return a dictionary with all relevant metrics
        "loss": loss_val_avg, 
        "accuracy": accuracy_score(true_vals, predictions),
        "true_labels": true_vals,  
        "predicted_labels": predictions
    }

#
# define the function to show the directory structure
def display_directory_structure_limited(root_dir, max_files=3):
    for root, dirs, files in os.walk(root_dir):
        level = root.replace(root_dir, '').count(os.sep)
        indent = ' ' * 4 * level
        print(f"{indent}{os.path.basename(root)}/")
        sub_indent = ' ' * 4 * (level + 1)
        for i, f in enumerate(files):
            if i < max_files:
                print(f"{sub_indent}{f}")
            else:
                print(f"{sub_indent}...")
                break

#
#
