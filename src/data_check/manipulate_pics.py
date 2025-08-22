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
import random                                                                   #>> for shuffling the data
import shutil                                                                   #>> lib for higher-level file operations, copying and deleting entire directories etc


def check_resolution(folder_path):
    """
    Checks if all images in a folder have the same resolution
    # folder_path= complete folder name from where to check all the images
    # success1= bool value, whether the function completed the task successful(True)
    #
    # returns: success1 and current_res (common resolution)
    """
    success1= False
    files = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
    if not files:
        print(f"No image files found in '{folder_path}'.")
        return

    # Read the first image to get the reference resolution
    first_image_path = os.path.join(folder_path, files[0])
    first_image = cv2.imread(first_image_path)
    ref_res = first_image.shape[:2]                 #>> evaluate the height, width

    print(f"--- Resolution Check for '{folder_path}' ---")
    print(f"{' '*15} Reference resolution: {ref_res[1]}x{ref_res[0]} pixels.")

    inconsistent_images = []
    for file_name in files[1:]:
        img_path = os.path.join(folder_path, file_name)
        img = cv2.imread(img_path)
        current_res = img.shape[:2]

        if current_res != ref_res:
            inconsistent_images.append(file_name)

    if inconsistent_images:
        print("❌ Resolution check failed! The follwing pictures in folder: {folder_path} have a different resolution:")
        for img in inconsistent_images:
            print(f"  - {img}")
    else:
        print("✅ Resolution check passed! All images in folder: {folder_path} have the same resolution.")
        success1= True
    return(success1, current_res)


def resize_images(input_folder, output_folder, target_resolution):
    """
    # Resizes all images in an input_folder to the target resolution and saves them to output_folder
    # ATTENTION: Even if the original pics are in JPG format this function stores the processed images 
    # in PNG format which does not lose information! This format is recommended for model training
    # input_folder= complete folder name from where to copy the data from
    # output_folder= complete folder name to which the data has to be copied
    # target_resolution= 2 element vector with the wanted resolution
    # success1= bool value, whether the function completed the task successful(True)
    #
    # returns: success1
    """
    success1= False
    if not isinstance(target_resolution, (list, tuple)) or len(target_resolution) != 2:                             #>> Check if target_resolution is a tuple or list of two numbers
        print(f" ❌ Error: 'target_resolution' must be a tuple or list of two integers (e.g. (256, 256))")
        print(f"       You provided: {target_resolution} (type: {type(target_resolution)})")
        return False
    os.makedirs(output_folder, exist_ok=True)                                                                       #>> create the output_folder  if it does not exist
    files = [f for f in os.listdir(input_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
    if not files:
        print(f"No image files found in '{input_folder}' Skipping resize")
        return(success1)

    print(f">>> Resizing images in '{input_folder}' to: {target_resolution[1]} 'x' {target_resolution[0]}...")
    for filename in files:
        try:
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)
            
            img = cv2.imread(input_path)
            resized_img = cv2.resize(img, (target_resolution[1], target_resolution[0]))
            cv2.imwrite(output_path, resized_img)
            success1= True
            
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
    # input_folder= complete folder name from where to copy the data from
    # output_folder= complete folder name to which the data has to be copied
    # success1= bool value, whether the function completed the task successful(True)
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

    print(f"--- start normalizing images from: '{input_folder}' to >>> {output_folder}")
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


def split_data(input_folder, output_folder, splitfactor):
    """
    # this function takes all the numpy array files from input_folder splits them into training, validation and testing subfolders
    # according to the factor "splitfactor"
    # input_folder= complete folder name from where to copy the data from
    # output_folder= complete folder name to which the data has to be copied
    # splitfactor= 3 dictionary with the splitfactors for train, validata and test data
    # success1= bool value, whether the function completed the task successful(True) 
    #
    # returns: success1
    """
    success1= False
    all_files = [f for f in os.listdir(input_folder) if f.endswith('.npy')]                             #>> Get all the .npy files from the input_folder
    if not all_files:
        print(f" ❌ No .npy files found in '{input_folder}' Skipping data split.")
        return (success1)

    print(f"--- Starting data split operation for {len(all_files)} files ---")    
    random.shuffle(all_files)                                                                           #>> Shuffle the files to ensure a random distribution
    
    total_files = len(all_files)                                                                        #>> Calculate the number of total files for each split
    train_count = int(total_files * splitfactor['train'])                                               #>> Calculate the number of training files
    validation_count = int(total_files * splitfactor['validation'])                                     #>> Calculate the number of validation files
        
    train_files = all_files[:train_count]                                                               #>> put the first train_count files to the train data
    validation_files = all_files[train_count:train_count + validation_count]                            #>> put the files from train_count up to (train_count + validation_count) to validation data
    test_files = all_files[train_count + validation_count:]                                             #>> rest goes to test data

    train_folder = os.path.join(output_folder, 'train')                                                 #>> Define the 3 subfolders for the splitted data
    validation_folder = os.path.join(output_folder, 'validation')
    test_folder = os.path.join(output_folder, 'test')
    
    os.makedirs(train_folder, exist_ok=True)                                                            #>> create the 3 subfolders for the splitted data
    os.makedirs(validation_folder, exist_ok=True)
    os.makedirs(test_folder, exist_ok=True)    
    try:                                                                                                #>> Copy the 3 file sets to their respective new folders
        for filename in train_files:
            #print(f"--- splitting training set: {len(train_files)} files ({splitfactor['train'] * 100}%)")
            shutil.copy(os.path.join(input_folder, filename), os.path.join(train_folder, filename))
        for filename in validation_files:
            #print(f"--- splitting validation set: {len(validation_files)} files ({splitfactor['validation'] * 100}%)")
            shutil.copy(os.path.join(input_folder, filename), os.path.join(validation_folder, filename))
        for filename in test_files:
            #print(f"--- splitting test set: {len(test_files)} files ({splitfactor['test'] * 100}%)")
            shutil.copy(os.path.join(input_folder, filename), os.path.join(test_folder, filename))
        success1 = True
    except Exception as e:
        print(f" ❌ Failure during file copy: {e}")

    if success1:
        print(f" ✅ splitting operation on folder: {input_folder} complete! data stored in: {output_folder}")
    else:
        print(f" ❌ Failure! splitting data set of folder: {input_folder} failed")
    return(success1)


def augment_images(input_folder, output_folder, how1):
    """
    # Create extra augmented images from the cleaned originals, to provide "more" data for model training
    # that helps to prevent overfitting
    # it takes all immages in input_folder augments them according to the value in "how1" and stores them in the new given folder output_folder
    # The value of how1 can be:
    # "rotate":     for Rotation > teaches the model to recognize the lungs and infection regardless of the patient's exact orientation
    # "flipping":   for Flipping > flipping horizontally helps the model understand that a left lung is the same as a right lung and that 
    #                               disease patterns are often symmetrical
    # "contrast":   for Changes Contrast > helps the model generalize to X-rays that may have been taken with different machine settings
    # "brightness": for Changes in Brightness > helps the model generalize to X-rays that may have been taken with different machine settings
    # "zooming":    for Zooming > teaches the model to focus on the lung area, even if it's slightly different in size or position 
    #                               from one image to the next.
    # "cropping":   for Cropping > teaches the model to focus on the lung area, even if it's slightly different in size or position 
    #                               from one image to the next
    # input_folder= complete folder name from where to copy the data from
    # output_folder= complete folder name to which the data has to be copied
    # 
    # success1= bool value, whether the function completed the task successful(True) 
    #
    # returns: success1
    """
    success1= False
    print("XXXXXXXXXXXXXXXXX  augmentation function UNDER CONSTRUCTION XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")

    if success1:
        print(" ✅ augmentation operation: {how1} on folder: {input_folder} complete")
    else:
        print(" ❌ Failure! augmentation operation: {how1} on folder: {input_folder} failed")

    return(success1)