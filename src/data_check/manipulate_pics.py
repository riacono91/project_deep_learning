"""
# project: cov-19
# project mentor: 
# project team: Rita, Nizar, Stephen
# project kick off: 2025-08-11
# verion: 2025-08-19_1 
# Type: function
# Task: this file is a collection of functions to manipulate the given data set of pictures 
# (resize, normalize, data augmentation etc.)
#
# variables section: -------------------------------------------------------------------------------------------------------
#
#
# remark section: ----------------------------------------------------------------------------------------------------------
# 
#
"""
import numpy as np
import pandas as pd
import os                                                                       #>> lib to interact with the OP-system, creating directories, listing files etc
import cv2                                                                      #>> lib Reading/writing images, resizing, handling images as NumPy arrays
import hashlib                                                                  #>> creating unique fingerprints of files


def check_resolution(folder_path):
    """
    Checks if all images in a folder have the same resolution
    #
    # returns: common resolution
    """
    files = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
    if not files:
        print(f"No image files found in '{folder_path}'.")
        return

    # Read the first image to get the reference resolution
    first_image_path = os.path.join(folder_path, files[0])
    first_image = cv2.imread(first_image_path)
    ref_res = first_image.shape[:2]                 #>> evaluate the height, width

    print(f"--- Resolution Check for '{folder_path}' ---")
    print(f"Reference resolution: {ref_res[1]}x{ref_res[0]} pixels.")

    inconsistent_images = []
    for file_name in files[1:]:
        img_path = os.path.join(folder_path, file_name)
        img = cv2.imread(img_path)
        current_res = img.shape[:2]

        if current_res != ref_res:
            inconsistent_images.append(file_name)

    if inconsistent_images:
        print("❌ Resolution check failed! Inconsistent resolutions found:")
        for img in inconsistent_images:
            print(f"  - {img}")
    else:
        print("✅ Resolution check passed! All images have the same resolution.")
    return(current_res)


def resize_images(input_folder, output_folder, target_resolution):
    """
    # Resizes all images in an input_folder to the target resolution and saves them to output_folder
    # ATTENTION: Even if the original pics are in JPG format this function stores the processed images 
    # in PNG format which does not lose information! This format is recommended for model training
    #
    # returns: the success1 bool flag True if everything worked fine
    """
    success1= False
    os.makedirs(output_folder, exist_ok=True)
    files = [f for f in os.listdir(input_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
    if not files:
        print(f"No image files found in '{input_folder}'. Skipping resize.")
        return(success1)

    print(f">>> Resizing images in '{input_folder}' to {target_resolution[1]}x{target_resolution[0]}...")
    for filename in files:
        try:
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)
            
            img = cv2.imread(input_path)
            resized_img = cv2.resize(img, (target_resolution[1], target_resolution[0]))
            cv2.imwrite(output_path, resized_img)
            
        except Exception as e:
            print(f" ❌ Error resizing image {filename}: {e}")
            success1= False
            return(success1)
    print(" ✅ Resizing complete.")
    return(success1)


def normalize_images(input_folder, output_folder):
    """
    # Normalizes the pixel values of images in a folder to a range of 0 to 1
    # ATTENTION: from here onward the images are not visible anymore, they are just numpy arrays
    #
    # returns: the success1 bool flag True if everything worked fine
    """
    success1= False
    os.makedirs(output_folder, exist_ok=True)
    files = [f for f in os.listdir(input_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
    if not files:
        print(f" ❌ Nothing to normalize! No image files found in '{input_folder}'")
        success1= False
        return(success1)

    print(f"--- start normalizing images from: '{input_folder}' and copying it to: {output_folder}")
    for filename in files:
        try:
            input_path = os.path.join(input_folder, filename)           #>> construct the paths
            output_path = os.path.join(output_folder, filename) 

            img = cv2.imread(input_path)            
            normalized_img = img.astype(np.float32) / 255.0             #>> Convert to float and normalize by dividing by the max pixel value (255 for 8-bit images)
            np.save(output_path, normalized_img)                        #>> Save the former picture as a normalized NumPy array
            #cv2.imwrite(output_path, normalized_img * 255)              #>> Save the original image back that anihilates the normalization
            success1= True            
        except Exception as e:
            success1= False
            print(f" ❌ Error normalizing image {filename}: {e}")
            exit()
    print(" ✅ Normalization complete.")
    return(success1)
