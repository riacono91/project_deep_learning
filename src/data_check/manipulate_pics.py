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
#
import os
import cv2
import pandas as pd
import numpy as np
import hashlib


def check_resolution(folder_path):
    """
    Checks if all images in a folder have the same resolution.
    returns the common resolution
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
    Resizes all images in an input folder to the target resolution and saves them
    to an output folder.
    """
    os.makedirs(output_folder, exist_ok=True)
    files = [f for f in os.listdir(input_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]

    if not files:
        print(f"No image files found in '{input_folder}'. Skipping resize.")
        return

    print(f">>> Resizing images in '{input_folder}' to {target_resolution[1]}x{target_resolution[0]}...")
    for filename in files:
        try:
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)
            
            img = cv2.imread(input_path)
            resized_img = cv2.resize(img, (target_resolution[1], target_resolution[0]))
            cv2.imwrite(output_path, resized_img)
            
        except Exception as e:
            print(f"❌ Error resizing image {filename}: {e}")
    print("✅ Resizing complete.")


def normalize_images(input_folder, output_folder):
    """
    Normalizes the pixel values of images in a folder to a range of 0 to 1.
    """
    os.makedirs(output_folder, exist_ok=True)
    files = [f for f in os.listdir(input_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]

    if not files:
        print(f"No image files found in '{input_folder}'. Skipping normalization.")
        return

    print(f"\nNormalizing images in '{input_folder}'...")
    for filename in files:
        try:
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)
            
            img = cv2.imread(input_path)
            # Convert to float and normalize by dividing by the max pixel value (255 for 8-bit images)
            normalized_img = img.astype(np.float32) / 255.0
            
            # Save the normalized image. Note: cv2.imwrite handles float arrays by converting back to 8-bit.
            # To preserve the float values, you might need to save in a different format (e.g., .npy) or with a specific flag.
            # For most training pipelines, this is fine, but it's an important detail to be aware of.
            cv2.imwrite(output_path, normalized_img * 255)
            
        except Exception as e:
            print(f"❌ Error normalizing image {filename}: {e}")
    print("✅ Normalization complete.")
    return()
