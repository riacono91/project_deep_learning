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
import random                                                                   #>> for shuffling the data
import shutil                                                                   #>> lib for higher-level file operations, copying and deleting entire directories etc
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict

def check_resolution(folder_path):
    """
    # Checks if all images in a folder have the same resolution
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

    print(f"--- Resolution Check for '{folder_path}' --- Reference resolution: {ref_res[1]}x{ref_res[0]} pixels")

    inconsistent_images = []
    for file_name in files[1:]:
        img_path = os.path.join(folder_path, file_name)
        img = cv2.imread(img_path)
        current_res = img.shape[:2]

        if current_res != ref_res:
            inconsistent_images.append(file_name)

    if inconsistent_images:
        print(f" ❌ Info: {len(inconsistent_images)} pictures in folder: {folder_path} have a different resolution:\n")
        #for img in inconsistent_images:
            #print(f"  - {img}")
    else:
        print(f" ✅ All {len(files)} images in folder: {folder_path} have the same resolution\n")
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


def maskcrop_images(input_folder_images, input_folder_masks, output_folder, target_size= None, save_PNG=False):
    """
    # crop all images in input_folder_images with their respective masks in input_folder_masks
    # ATTENTION: from here onward the images are not visible anymore, they are just numpy arrays
    # input_folder_images= complete folder name from where to take the images from
    # input_folder_masks= complete folder name from where to take the masks from
    # output_folder= complete folder name to which the cropped images has to be copied to
    # target_size=  optional tuple width and height for the final uniform size of all images
    # save_PNG= boolean flag whether additionally to the created cropped numpy files the visible PNG shall be created
    # success1= bool value, whether the function completed the task successful(True)
    #
    # returns: success1
    """
    success1= False
    input_folder_images = Path(input_folder_images)                                                                     #>> convert the paths to Path format
    input_folder_masks = Path(input_folder_masks)
    output_folder = Path(output_folder)

    try:                                                                                                                #>> always delete output_folder
        shutil.rmtree(output_folder)
        print(f" ✅ Successfully deleted existing folder: {output_folder}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {output_folder}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        return False
    
    output_folder.mkdir(parents=True, exist_ok=True)                                                                    #>> create output path
    
    image_files = [f for f in input_folder_images.iterdir() if f.suffix.lower() in ['.png', '.jpg', '.jpeg']]           #>> load all images
    mask_files = [f for f in input_folder_masks.iterdir() if f.suffix.lower() in ['.png', '.jpg', '.jpeg']]
    
    if not image_files:
        print(f" ❌ Nothing to crop! No image files found in '{input_folder_images}'")
        return False
    if not mask_files:
        print(f" ❌ Nothing to crop! No masks files found in '{input_folder_masks}'")
        return False
        
    image_filenames = {f.stem for f in image_files}                                                                     #>> extract all image filenames
    mask_filenames = {f.stem for f in mask_files}

    common_files = image_filenames.intersection(mask_filenames)                                                         #>> Find common files in masks and images to process
    if not common_files:
        print(" ❌ The number of image and mask files do not match or have different names. No files to process")
        return False

    print(f"--- Starting mask cropping of {len(common_files)} images, saving to: {output_folder}")
    
    processed_count = 0
    for filename_stem in common_files:
        image_path = input_folder_images / f"{filename_stem}.png"                                                       #>> .png type for images
        mask_path = input_folder_masks / f"{filename_stem}.png"                                                         #>> .png type for masks
        try:
            xray_img= cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)                                                 #>> read image and mask
            mask_img= cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            if xray_img is None or mask_img is None:
                print(f" ❌ Could not read image or mask for '{filename_stem}'. Skipping.")
                continue

            original_size= (xray_img.shape[1], xray_img.shape[0])                                                       #>> remember original size

            masked_img= cv2.bitwise_and(xray_img, xray_img, mask=mask_img)                                              #>> crop the image with its mask
            coords= cv2.findNonZero(mask_img)                                                                           #>> Find the bounding line arround the lung region
            if coords is None:                                                                                          #>> if NO bounding line could be found
                print(f" ❌ No lung region found in mask for '{filename_stem}'. Skipping.")
                continue
           
            x, y, w, h= cv2.boundingRect(coords)                                                                        #>> Create the smallest possible enclosing box for this bounding line
            cropped_img= masked_img[y:y+h, x:x+w]                                                                       #>> Crop the image to keep only the content inside the bounding box

            if target_size:                                                                                             #>> if a target size is given, resize to this
                final_img= cv2.resize(cropped_img, target_size, interpolation=cv2.INTER_AREA)
            elif original_size:                                                                                         #>> if original size is available
                final_img = cv2.resize(cropped_img, original_size, interpolation=cv2.INTER_AREA)
            else:                                                                                                       #>> if no size is given, then store just as cropped
                final_img = cropped_img

            output_filepath = output_folder / f"{filename_stem}.npy"                                                    #>> Save the resized image as a NumPy array
            np.save(str(output_filepath), final_img)

            if save_PNG:                                                                                                #>> if additional saving of PNG image is whished
                output_png_filepath = output_folder / f"{filename_stem}.png"
                cv2.imwrite(str(output_png_filepath), final_img)
            
            processed_count += 1                                                                                        #>> count up
            if processed_count % 200 == 0:
                print(f"Processed: {processed_count:10.0f}/{len(common_files):10.0f}", end='\r', flush=True)            #>> show progress
            
        except Exception as e:
            print(f" ❌ Error mask cropping the image {filename_stem}: {e}")
            continue

    print(f" ✅ Cropping with masks completed. {processed_count} images processed")

    success1= True
    return(success1)


def normalize_images(input_folder, output_folder, extension, save_PNG):
    """
    # Normalizes the pixel values of images in a folder to a range of 0 to 1
    # ATTENTION: from here onward the images are not visible anymore, they are just numpy arrays
    # input_folder= complete folder name from where to copy the data from
    # output_folder= complete folder name to which the data has to be copied
    # extension= string with the extension, that all normalized PNGs shall get
    # save_PNG= boolean flag whether additionally to the created numpy files the visible PNG shall be created
    # success1= bool value, whether the function completed the task successful(True)
    #
    # returns: the success1 bool flag True if everything worked fine
    """
    success1= False
    os.makedirs(output_folder, exist_ok=True)
    files = [f for f in os.listdir(input_folder) if f.endswith(('.npy'))]
    num_files= len(files)
    if not files:
        print(f" ❌ Nothing to normalize! No image files found in '{input_folder}'")
        success1= False
        return(success1)

    print(f"--- start normalizing: {num_files} images from: '{input_folder}' to >>> {output_folder}")
    processed_count = 0
    for filename in files:
        try:
            input_path = os.path.join(input_folder, filename)                                                           #>> construct the input file path
            img = np.load(input_path)                                                                                   #>> read the NUMPY ARRAY after masksplit_images !!!            
            normalized_img = img.astype(np.float32) / 255.0                                                             #>> Convert to float and normalize by dividing by the max pixel value (255 for 8-bit images)
            base_filename= filename.split('.')[0]                                                                       #>> extract the base name without any extensionm
            output_npy_path = os.path.join(output_folder, f"{base_filename}.npy")                                       #>> construct the output numpy file name WITH complete path
            np.save(output_npy_path, normalized_img)                                                                    #>> Save the former picture as a normalized NumPy array

            if save_PNG:                                                                                                #>> if the normalized image shall be additionally saved as PNG
                output_png_filepath = os.path.join(output_folder, f"{base_filename}{extension}.png")                    #>> construct the output PNG file name WITH complete path
                PNG_to_save= (normalized_img * 255).astype(np.uint8)                                                    #>> convert the normalized np array BACK to visible PNG
                cv2.imwrite(output_png_filepath, PNG_to_save)                                                           #>> Save the normalized image back to PNG for visual control
            success1= True            
        except Exception as e:
            success1= False
            print(f" ❌ Error normalizing image {filename}: {e}")
            exit()

        processed_count += 1                                                                                            #>> count up
        if processed_count % 500 == 0:
            print(f"Processed: {processed_count:10.0f}/{num_files:10.0f}", end='\r', flush=True)                        #>> show progress
    print(" ✅ Normalization complete.")
    return(success1)


def split_data(input_folder, output_folder, split_factor, category, extension, sub1, save_PNG):
    """
    # this function takes all the numpy array files from input_folder splits them into training, validation and testing subfolders
    # according to the factor "splitfactor"
    # input_folder= complete xray folder name from where to copy the data from
    # output_folder= complete masks folder name from where to copy the data from
    # split_factor= 3 dictionary with the splitfactors for train, validata and test data
    # category= string with the category name that is splitted
    # extension= string with the extension, that all splitted PNGs shall get
    # sub1= dictionary with the names of the subfolder names for data split
    # save_PNG= boolean flag whether additionally to the created cropped numpy files the visible PNG shall be created
    # 
    # success1= bool value, whether the function completed the task successful(True) 
    #
    # returns: success1
    """
    success1= False
    all_files = [f for f in os.listdir(input_folder) if f.endswith('.npy')]                                             #>> Get all the .npy files from the xray input_folder
    num_files= len(all_files)
    if not all_files:
        print(f" ❌ No .npy files found in '{input_folder}' Skipping data split")
        return (success1)

    print(f"--- Starting data split operation for:      {num_files} files")
    random.seed(42)                                                                                                     #>> set the base value for randomization 
    random.shuffle(all_files)                                                                                           #>> Shuffle the files to ensure a random distribution    
    
    total_files = len(all_files)                                                                                        #>> Calculate the number of total files for each split
    train_count = int(total_files * split_factor[sub1[0]])                                                              #>> Calculate the number of training files
    validation_count = int(total_files * split_factor[sub1[2]])                                                         #>> Calculate the number of validation files
    test_count = total_files - train_count - validation_count                                                           #>> remaining files go to the test set to avoid rounding errors  
      
    train_files = all_files[:train_count]                                                                               #>> put the first train_count files to the train data
    validation_files = all_files[train_count:(train_count + validation_count)]
    test_files = all_files[train_count + validation_count:]                                                             #>> rest goes to test data

    try:                                                                                                                #>> delete the target folder before splitting data
        shutil.rmtree(output_folder)
        print(f" ✅ Successfully deleted existing folder: {output_folder}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {output_folder}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()
    
    splits = {                                                                                                          #>> load the files of the different categories into a dictionary
        sub1[0]: train_files,
        sub1[2]: validation_files,
        sub1[1]: test_files
    }
    processed_count = 0
    for splitname in splits:                                                                                            #>> for all split categories create the subfolders 
        os.makedirs(os.path.join(output_folder, splitname), exist_ok=True)
    
    print(f"--- splitting in training set: {len(train_files)} files ({split_factor[sub1[0]] * 100}%) \
        validation set: {len(validation_files)} files ({split_factor[sub1[2]] * 100}%)     \
        test set: {len(test_files)} files ({split_factor[sub1[1]] * 100}%)")
    try:        
        for splitname, filenames in splits.items():                                                                     #>> for each categroy in dictionary splits
            num_files= len(filenames)
            processed_count= 0
            for filename in filenames:                                                                                  #>> for each image in list filenames
                base_name= filename.split('.')[0]                                                                       #>> extract the base name without any extensionm
                npy_source= os.path.join(input_folder, filename)                                                        #>> where does the picture come from
                npy_dest= os.path.join(output_folder, splitname, filename)                                              #>> where does the picture come from
                shutil.copy(npy_source, npy_dest)                                                                       #>> Copy the file to its respective new folder

                if save_PNG:                                                                                            #>> if the npy array shall be additionally saved as PNG
                    png_filename = f"{base_name}{extension}.png"
                    png_source = os.path.join(input_folder, png_filename)                                               #>> create the png filename WITH path
                    if os.path.exists(png_source):
                        png_dest = os.path.join(output_folder, splitname, png_filename)
                        shutil.copy(png_source, png_dest)                                                               #>> copy the file from png_source to png_dest
                    else:
                        print(f" ❌ Warning: Corresponding PNG: {png_source} for:       {filename} not found")
                processed_count += 1                                                                                    #>> count up
                if processed_count % 500 == 0:
                    print(f"Processed: {processed_count:10.0f}/{num_files:10.0f}", end='\r', flush=True)                #>> show progress
                
        print(f" ✅ Data splitting complete")   
        success1 = True
    except Exception as e:
        success1 = False
        print(f" ❌ Failure during data splitting for category: {category}\n {e}")

    return(success1)


def augment_images(input_folder, output_folder, how1, save_PNG, additional=0):
    """
    # Creates an additional augmented images set from the cleaned originals, to provide "more" data for model training
    # that helps to prevent overfitting
    # it takes all immages in input_folder flips them according to the value in "how1" and stores them in the new given folder output_folder
    # input_folder= complete folder name from where to copy the data from
    # output_folder= complete folder name to which the data has to be copied
    # how1= keyword which augmentation of the list augment_type shall be applied
    # save_PNG= boolean flag whether additionally to the created numpy files the visible PNG shall be created
    # additional= variable with different meaning dependend on the selected way of augmentation
    # 
    # The value of how1 can be:
    # "rotate"      : for Rotation > teaches the model to recognize the lungs and infection regardless of the patient's exact orientation
    # "flip_hori"   : for Flipping > flipping horizontally helps the model understand that a left lung is the same as a right lung and that 
    #                               disease patterns are often symmetrical
    # "contrast"    : for Changes Contrast > helps the model generalize to X-rays that may have been taken with different machine settings
    # "brightness"  : for Changes in Brightness > helps the model generalize to X-rays that may have been taken with different machine settings
    # "zoom"        : for Zooming > teaches the model to focus on the lung area, even if it's slightly different in size or position 
    #                               from one image to the next.
    # "crop"        : for Cropping > teaches the model to focus on the lung area, even if it's slightly different in size or position 
    #                               from one image to the next
    # -------------------------------------------------------------------------------------------------------------------------------------------
    # cropping as an augmentation technique: the goal is to create slightly different versions of the original image to make your
    # model more robust. The crops are often applied randomly or with minor variations
    # -------------------------------------------------------------------------------------------------------------------------------------------
    # 
    # success1= bool value, whether the function completed the task successful(True) 
    #
    # returns: success1
    """
    success1= False
    augment_type={0: 'flip_hori', 1: 'rotate', 2: 'contrast', 3: 'brightness', 4: 'zoom', 5: 'crop'}       #>> define the possible augment types
    os.makedirs(output_folder, exist_ok=True)
    files = [f for f in os.listdir(input_folder) if f.endswith('.npy')]
    if not files:
        print(f" ❌ No .npy files found in '{input_folder}' Skipping this augmentation")
        return False
    if how1.lower()== augment_type[0]: 
         print(f"--- starting{' '*10}horizontal flipping of images from:  {input_folder}\n{' '*52}to>>>  {output_folder} ")
    elif how1.lower()== augment_type[1]:
        print(f"--- starting {additional:18}° rotation of images from:  {input_folder}\n{' '*52}to>>>  {output_folder} ")
    elif how1.lower()== augment_type[2]:
        print(f"--- starting contrast change with factor: {additional:9.4f} from:  {input_folder}\n{' '*52}to>>>  {output_folder} ")
    elif how1.lower()== augment_type[3]:
        print(f"--- starting brightness change with factor: {additional:7.4f} from:  {input_folder}\n{' '*52}to>>>  {output_folder} ")
    elif how1.lower()== augment_type[4]:
        print(f"--- starting zooming change with factor: {additional:10.4f} from:  {input_folder}\n{' '*52}to>>>  {output_folder} ")
    elif how1.lower()== augment_type[5]:
        print(f"--- starting cropping change with factor: {additional:9.4f} from:  {input_folder}\n{' '*52}to>>>  {output_folder} ")

    for filename in files:
        try:
            input_path = os.path.join(input_folder, filename)                                                   #>> build complete path
            img_array = np.load(input_path)                                                                     #>> load the image
            augmented_img = None
            output_filename = None
            base_filename = filename.split('.')[0]                                                              #>> isolate the base filename

            if how1.lower()== augment_type[0]:                                                                  #>> flip horizontal               
                augmented_img= cv2.flip(img_array, 1)                                                           #>> 1 for horizontal flip
                output_filename= f"{base_filename}_{augment_type[0]}" 

            elif how1.lower()== augment_type[1]:                                                                #>> rotate
                angle= additional                                                                               #>> angle how much to rotate
                rows, cols= img_array.shape
                M= cv2.getRotationMatrix2D(((cols - 1) / 2.0, (rows - 1) / 2.0), angle, 1)
                augmented_img= cv2.warpAffine(img_array, M, (cols, rows))
                output_filename= f"{base_filename}_{augment_type[1]}_{angle}"                                   #>> create correct new name

            elif how1.lower()== augment_type[2]:                                                                #>> change contrast
                contrast1= additional                                                                           #>> contrast factor
                augmented_img = cv2.multiply(img_array, np.array([contrast1]))                                  #>> apply the contrast factor
                augmented_img = np.clip(augmented_img, 0, 1)                                                    #>> Clip values to stay within 0-1 range
                eof_filename= f"{contrast1:.2f}".replace('.', '-')                                              #>> convert the factor to a non dot string
                output_filename= f"{base_filename}_{augment_type[2]}_{eof_filename}"                            #>> create correct new name

            elif how1.lower()== augment_type[3]:                                                                #>> change brightness
                brightness_factor = additional                                                                  #>> the value to add to each pixel brightness
                augmented_img = cv2.add(img_array, np.array([brightness_factor]))                               #>> add the brightness value
                augmented_img = np.clip(augmented_img, 0, 1)                                                    #>> Clip values to stay within 0-1 range
                eof_filename= f"{brightness_factor:.2f}".replace('.', '-')                                      #>> convert the factor to a non dot string
                output_filename= f"{base_filename}_{augment_type[3]}_{eof_filename}"                            #>> create correct new name

            elif how1.lower()== augment_type[4]:                                                                #>> zoom images !! always upscale
                zoom_factor = additional                                                                        #>> the zoom factor to use
                rows, cols = img_array.shape                                                                    #>> extract the actual numbers and rows of the image
                new_rows, new_cols = int(rows / zoom_factor), int(cols / zoom_factor)                           #>> caluculate the rounded numbers of zoomed rows and columns
                
                start_row = (rows - new_rows) // 2                                                              #>> Calculate the starting point for a centered crop box
                start_col = (cols - new_cols) // 2

                cropped_img = img_array[start_row:start_row + new_rows, start_col:start_col + new_cols]         #>> Perform the crop in the center
                augmented_img = cv2.resize(cropped_img, (cols, rows), interpolation=cv2.INTER_LINEAR)           #>> Resize the cropped image back to the original dimensions

                eof_filename= f"{zoom_factor:.2f}".replace('.', '-')                                            #>> convert the factor to a non dot string
                output_filename= f"{base_filename}_{augment_type[4]}_{eof_filename}"                            #>> create correct new name

            elif how1.lower()== augment_type[5]:                                                                #>> crop images
                crop_factor = additional                                                                        #>> the factor how much of the images has to be cut away
                rows, cols = img_array.shape                                                                    #>> extract the actual numbers and rows of the image
                new_rows, new_cols = int(rows * crop_factor), int(cols * crop_factor)                           #>> caluculate the rounded numbers of zoomed rows and columns
                if (new_rows > rows or new_rows <=0) or (new_cols > cols or new_cols <=0):                      #>> check whether the crop factor has been choosen right
                    print("❌ Crop size is NOT in the images dimension bounds, adjust crop factor")
                    exit()
                np.random.seed(42)                                                                              #>> choose a start value (seed) for randomization
                start_row = np.random.randint(0, rows - new_rows + 1)                                           #>> randomly select the lower left start corner of crop box
                start_col = np.random.randint(0, cols - new_cols + 1)

                cropped_img = img_array[start_row:start_row + new_rows, start_col:start_col + new_cols]         #>> Perform the crop in the center
                augmented_img = cv2.resize(cropped_img, (cols, rows), interpolation=cv2.INTER_LINEAR)           #>> Resize the cropped image back to the original dimensions

                eof_filename= f"{crop_factor:.2f}".replace('.', '-')                                            #>> convert the factor to a non dot string
                output_filename= f"{base_filename}_{augment_type[5]}_{eof_filename}"                            #>> create correct new name

            else: 
                print(f" ❌ This augmentation operation: {how1} is not suported at the moment")
                success1= False
                return(success1)

            if augmented_img is not None:                                                                       #>> if a augmented image has been created
                output_path = os.path.join(output_folder, output_filename)
                #print(" output_path: ", output_path)
                np.save(output_path, augmented_img)
                if save_PNG:                                                                                    #>> if the visible PNG shall be stored as well
                    output_png_filepath = os.path.join(output_folder, output_filename.split('.')[0] + '.png')
                    img_to_save = (augmented_img * 255).astype(np.uint8)                                        #>> convert npy back to png format
                    cv2.imwrite(output_png_filepath, img_to_save)
                success1 = True                
                
        except Exception as e:                                                                                  #>> when something went wrong
            success1 = False
            print(f" ❌ Error augmenting image {filename} with {how1}\n: {e}")
            exit()

    if success1:
        print(f" ✅ augmentation operation: {how1} complete")
    else:
        print(f" ❌ Failure! of augmentation operation: {how1} on folder: {input_folder}")
    return(success1)




def histogram_match(input_folder, output_folder, splits_dict, category, image_subfolder, reference_split= None, reference_path=None, save_PNG=False):
    """
    # Apply histogram matching to all images in a 3-level folder structure. For each category + datatype combination, the mean histogram is computed
    # from the images in the specified reference_split (e.g. "Train"), and applied to all splits (Train, Test, Val)
    #
    # Optionally, the computed mean reference matrices are saved as .npy and .csv if a reference_path is provided
    #
    # Parameters:
    # input_folder= (str) complete folder name from where to copy the data from
    # output_folder= (str) complete folder name to which the data has to be copied
    # splits_dict= dictionary with the names of the subfolder names of the spltted data
    # category= (str) name of category
    # image_subfolder= dictionary with the sub folder name where the images are stored
    # reference_split=  (str) subfolder name whose images are used to compute the average reference histogram for THIS category
    # reference_path (str or Path, optional): If provided, path where reference .npy and .csv files will be stored    # 
    # save_PNG= boolean flag whether additionally to the created numpy files the visible PNG shall be created
    # success1= bool value, whether the function completed the task successful(True) 
    #
    # returns: success1
    # 
    """
    from skimage import exposure
    success1= False
    input_folder = Path(input_folder)                                                                           #>> make sure the folder path are pathlib style
    output_folder = Path(output_folder)
    try:                                                                                                        #>> delete the output folder before adjusting the Histograms
        shutil.rmtree(output_folder)
        print(f" ✅ Successfully deleted existing folder: {output_folder}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {output_folder}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()
    output_folder.mkdir(parents=True, exist_ok=True)                                                            #>> create new empty output folder

    if reference_path:                                                                                          #>> if a path for saving the reference histogram maps is given
        reference_path = Path(reference_path)
        reference_path.mkdir(parents=True, exist_ok=True)
    else:
        print(" ℹ️ No reference_path provided, reference matrices will not be saved")

    ref_images = []
    reference_dir = Path(reference_split)
    if not reference_dir.exists():                                                                          #>> if reference directory doesn't exist, then error
        print(f" ❌ Error: reference folder {reference_dir} not found")
    
    all_files = [f for f in reference_dir.glob('*.npy')]                                                    #>> Get all the .npy files from the reference_split
    num_files= len(all_files)
    if not all_files:
        print(f" ❌ Error: No .npy files found in {reference_dir}. Cannot compute reference histogram.")

    try:
        first_image_data = np.load(all_files[0])
        target_shape = first_image_data.shape
        ref_images.append(first_image_data)
    except Exception as e:
        print(f" ❌ Error loading first reference image: {e}. Skipping category.")
    processed_count= 0
    for img_file in all_files:                                                                              #>> for all images from the chosen reference_split
        try:
            img_data = np.load(img_file)                                                                    #>> load the .npy image
            if img_data.shape == target_shape:
                ref_images.append(img_data)
            else:
                print(f"⚠️ Skipping image {img_file} due to inconsistent shape: {img_data.shape} (Expected: {target_shape})")
            processed_count += 1                                                                            #>> count up
            if processed_count % 500 == 0:
                print(f"Processed: {processed_count:10.0f}/{num_files:10.0f}", end='\r', flush=True)        #>> show progress
        except Exception as e:
            print(f" ❌ Error loading image {img_file}: {e}")
            continue

    if not ref_images:                                                                                      #>> Check if no reference images were found, then error                  
        print(f" ❌ Error: no images loaded from {reference_split}, can not compute reference histogram")
        success1= False
        return (success1)

    ref_img_mean = np.mean(np.stack(ref_images, axis=0), axis=0)                                            #>> Compute the mean image to use as reference
    # ref_img_mean_uint8 = exposure.rescale_intensity(ref_img_mean, out_range=(0, 255)).astype(np.uint8)      #>> make sure mean image is in a suitable format (e.g., uint8) for histogram matching
    ref_img_mean_norm = exposure.rescale_intensity(ref_img_mean, out_range=(0,1)).astype(np.float32)

    if reference_path:                                                                                      #>> Save the reference image if a reference path is provided
        ref_name = f"{category}_reference"
        np.save(reference_path / f"{ref_name}.npy", ref_img_mean_norm)                                     #>> Save as .npy file
        np.savetxt(reference_path / f"{ref_name}.csv", ref_img_mean_norm, fmt="%d", delimiter=",")         #>> Save as .csv file
        print(f" ✅ Reference mean image saved to {reference_path / ref_name}.npy")

    for split in splits_dict.values():                                                                      #>> Apply to all given split sub folder (Train, Test, Val)                        
        in_dir = input_folder /split 
        out_dir = output_folder / split
        out_dir.mkdir(parents=True, exist_ok=True)                                                          #>> Create output directory if it doesn't exist                    

        if not in_dir.exists():                                                                             #>> if input directory doesn't exist, then error
            print(f" ❌ Error: input folder {in_dir} not found")       
            continue

        print(f"--- Applying histogram matching for {split}...")
        processed_count= 0
        for img_file in in_dir.glob("*.npy"):                                                               #>> Process each image in the input directory
            try:
                input_img = np.load(img_file)                                                               #>> load image
                
                # matched_img = exposure.match_histograms(input_img, ref_img_mean_uint8)    
                matched_img = exposure.match_histograms(input_img, ref_img_mean_norm)                  # Apply histogram matching to the image
                out_path_npy = out_dir / img_file.name
                np.save(out_path_npy, matched_img)                                                          # Save the matched image

                if save_PNG:                                                                                #>> if PNG shall be saved too
                    matched_img_uint8 = exposure.rescale_intensity(matched_img, out_range=(0, 255)).astype(np.uint8)        #>> Normalize and convert to uint8 back to PNG
                    out_path_png = out_dir / (img_file.stem + ".png")
                    cv2.imwrite(str(out_path_png), matched_img_uint8)

            except Exception as e:
                print(f" ❌ Error processing image {img_file}: {e}")
                continue

            processed_count += 1                                                                            #>> count up
            if processed_count % 500 == 0:
                print(f"Processed: {processed_count:10.0f}", end='\r', flush=True)                          #>> show progress
         
    print(f" ✅ all histogram matching completed. Results saved in {output_folder}")
    
    return True


def plot_histograms(input_folder: str, output_plot_folder:str, reference_path:str, splits_dict: Dict[str, str], category: str, sample_size: int = 20):
    """
    #Generates and saves a set of histogram plots for each data split within a category.
    #This function visually confirms that histogram matching has been applied correctly.
    #
    # The function computes and plots the histogram of a reference image (the mean of the training data)
    # and then plots histograms for a random sample of images from each data split (Train, Test, Val).
    #
    # Parameters:
    # input_folder= (str) complete folder name from where to copy the data from
    # output_plot_folder= (str) complete folder name to which the generated plots shall be stored
    # reference_path (str or Path) path where the reference .npy and .csv files are stored
    # splits_dict= dictionary with the names of the subfolder names of the splitted data
    # category = (str) Name of the category being processed
    # sample_size = (int) The number of images to sample from each split for plotting
    # success1= bool value, whether the function completed the task successful(True)
    # 
    # returns:
    # (bool) True if the function completed successfully, False otherwise.
    """
    # Use Pathlib for robust path handling
    input_folder = Path(input_folder)
    output_plot_folder = Path(output_plot_folder)
    reference_path = Path(reference_path)
    try:
        shutil.rmtree(output_plot_folder)
        print(f" ✅ Successfully deleted existing plot folder: {output_plot_folder}")
    except FileNotFoundError:
        print(f" ℹ️ Plot folder did not exist, no deletion needed: {output_plot_folder}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        return False
    output_plot_folder.mkdir(parents=True, exist_ok=True)
    
    # Locate the reference image (assumes it's saved in the parent directory of the splits)
    reference_path = reference_path / f"{category}_reference.npy"
    if not reference_path.exists():
        print(f" ❌ Reference file not found: {reference_path}. Cannot generate plots.")
        return False
    
    reference_img = np.load(str(reference_path))
    
    # Plot the reference histogram
    plt.figure(figsize=(8, 6))
    plt.title(f'Reference Histogram for {category}')
    plt.hist(reference_img.ravel(), bins=256, range=[0, 256], color='red', alpha=0.7)
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Frequency')
    plt.savefig(str(output_plot_folder / "0_reference_histogram.png"))
    plt.close()
    print(f" ✅ Reference histogram plot saved to {output_plot_folder / '0_reference_histogram.png'}")
    
    success1 = False
    
    # Iterate through each data split and create plots
    for split_name, split_folder in splits_dict.items():
        split_path = input_folder / split_folder
        if not split_path.exists():
            print(f" ❌ Split folder not found: {split_path}. Skipping.")
            continue
            
        all_files = list(split_path.glob("*.npy"))
        
        if not all_files:
            print(f"⚠️ No .npy files found in {split_path}. Skipping.")
            continue
        
        # Randomly sample a subset of files to plot
        np.random.shuffle(all_files)
        sample_files = all_files[:sample_size]
        
        print(f"--- Generating plots for split: {split_folder}...")
        
        # Create a combined plot for the sampled images
        plt.figure(figsize=(10, 8))
        plt.title(f'Sampled Histograms for: {split_folder} Split ({len(sample_files)} images)')
        
        for file_path in sample_files:
            try:
                img = np.load(str(file_path))
                plt.hist(img.ravel(), bins=256, range=[0, 256], alpha=0.3)
            except Exception as e:
                print(f" ❌ Error loading image {file_path}: {e}")
                continue
                
        plt.xlabel('Pixel Intensity')
        plt.ylabel('Frequency')
        plt.savefig(str(output_plot_folder / f"{split_folder}_{split_name}_histograms.png"))
        plt.close()
        
        print(f" ✅ Plots for: {split_folder} split saved to {output_plot_folder}")
        
    print(" ✅ All histogram plots generated successfully.")
    success1 = True
    return success1


def save_images_to_npy(input_folder: str, output_folder:str, splits_dict: Dict[str, str], category: str):
    """
    # transforms each image of the given input_folder tree into 1 dim .npy images and stores them in a separate .npy file for each subcategory
    # 
    # Parameters:
    # input_folder= (str) complete folder name from where to load the images from
    # output_folder= (str) complete folder name to which the generated .npy files shall be stored
    # success1= bool value, whether the function completed the task successful(True)
    #
    # splits_dict= dictionary with the names of the subfolder names of the splitted data
    # category= (str) name of category that is to be processed
    # 
    # returns:
    # (bool) True if the function completed successfully, False otherwise.
    """
    import glob
    success1 = False
    input_folder = Path(input_folder)                                                           #>> Pathlib for robust path handling
    output_folder = Path(output_folder)
    try:
        for split_name in splits_dict.values():                                                 #>> for each subfolder defined by the splits_dict (e.g., 'train', 'test', 'validation')
            split_path = input_folder / split_name
                        
            if not split_path.is_dir() or not any(split_path.iterdir()):                        #>> Check if the split folder exists and contains files
                print(f" ⚠️ Skipping '{split_name}' as the folder does not exist or is empty: {split_path}")
                continue

            print(f"--- flattening all images in folder: '{split_path}'")            
            npy_files = glob.glob(os.path.join(split_path, '*.npy'))                            #>> find the path-names of all .npy files in the current split folder
            
            if not npy_files:
                print(f" ⚠️ No .npy files found in {split_path}")
                continue

            image_data = []
            labels = []            
            processed_count= 0
            for file_path in npy_files:                                                         #>> for each image 
                try:
                    img_array = np.load(file_path)                                              #>> load .npy image
                    flattened_img = img_array.flatten()                                         #>> load .npy image
                    image_data.append(flattened_img)                                            #>> append the image to image_data
                    labels.append(category)                                                     #>> append the label data for this image
                except Exception as e:
                    print(f" ❌ Error processing file {file_path}: {e}")
                    continue

                processed_count += 1                                                            #>> count up
                if processed_count % 500 == 0:
                    print(f"--- Processed: {processed_count:10.0f}", end='\r', flush=True)      #>> show progress

            if not image_data:                                                                  #>> if NO image could be loaded
                print(f" ❌ No valid image data could be loaded from {split_path}")
                continue

            
            image_data_np = np.stack(image_data)                                                #>> Convert lists to NumPy arrays
            labels_np = np.array(labels)
            #df = pd.DataFrame(image_data)                                                      #>> Create a DataFrame and add a 'label' column
            #df['label'] = category            
            #data_file_name = f"{category}_{split_name}.csv"                                    #>> Construct the csv file name
            #output_path = output_folder / csv_file_name
            #df.to_csv(output_path, index=False)                                                 #>> save the dataFrame to csv file
            data_file_name = f"{category}_{split_name}_data.npy"                                #>> Construct the .npy array file name
            labels_file_name = f"{category}_{split_name}_labels.npy"
            data_output_path = output_folder / data_file_name
            labels_output_path = output_folder / labels_file_name
            print(f">>>  writing .csv file: {data_output_path}")                                                           
            np.save(data_output_path, image_data_np)                                            #>> save the .npy arrays to files
            np.save(labels_output_path, labels_np)            
            print(f" ✅ Successfully created .npy files: {data_output_path}")

        print("\n ✅ All images converted and saved in .npy files")
        success1 = True
    except Exception as e:
        print(f" ❌ An unexpected error occurred: {e}")
        success1 = False

    return success1




################## old functions ########################################################################################


def dual_split_data(xray_input_folder, mask_input_folder, xray_output_folder, mask_output_folder, split_factor):
    """
    # this function takes all the numpy array files from input_folder splits them into training, validation and testing subfolders
    # according to the factor "splitfactor"
    # xray_input_folder= complete xray folder name from where to copy the data from
    # mask_input_folder= complete xray folder name to which the data has to be copied
    # xray_output_folder= complete masks folder name from where to copy the data from
    # mask_output_folder= complete masks folder name to which the data has to be copied
    # split_factor= 3 dictionary with the splitfactors for train, validata and test data
    # success1= bool value, whether the function completed the task successful(True) 
    #
    # returns: success1
    """
    success1= False
    all_xray_files = [f for f in os.listdir(xray_input_folder) if f.endswith('.npy')]                               #>> Get all the .npy files from the xray input_folder
    if not all_xray_files:
        print(f" ❌ No .npy files found in '{xray_input_folder}' Skipping data split.")
        return (success1)

    print(f"--- Starting data split operation for {len(all_xray_files)} files ---")
    random.seed(42)                                                                                                 #>> set the base value for randomization    
    random.shuffle(all_xray_files)                                                                                  #>> Shuffle the files to ensure a random distribution
    
    
    total_files = len(all_xray_files)                                                                               #>> Calculate the number of total files for each split
    train_count = int(total_files * split_factor['train'])                                                           #>> Calculate the number of training files
    validation_count = int(total_files * split_factor['validation'])                                                 #>> Calculate the number of validation files
    test_count = total_files - train_count - validation_count                                                       #>> remaining files go to the test set to avoid rounding errors  
      
    train_files = all_xray_files[:train_count]                                                                      #>> put the first train_count files to the train data
    validation_files = all_xray_files[train_count:(train_count + validation_count)]
    test_files = all_xray_files[train_count + validation_count:]                                                    #>> rest goes to test data
    
    xray_train_folder = os.path.join(xray_output_folder, 'train')                                                   #>> Define the 3 subfolder paths for the splitted data
    xray_validation_folder = os.path.join(xray_output_folder, 'validation')
    xray_test_folder = os.path.join(xray_output_folder, 'test')                                             
    mask_train_folder = os.path.join(mask_output_folder, 'train')                                                   #>> #>> Define the 3 subfolder paths for the splitted data
    mask_validation_folder = os.path.join(mask_output_folder, 'validation')
    mask_test_folder = os.path.join(mask_output_folder, 'test')

    try:                                                                                                            #>> delete the xrays target folder before splitting data
        shutil.rmtree(xray_output_folder)
        print(f" ✅ Successfully deleted existing folder: {xray_output_folder}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {xray_output_folder}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()

    try:                                                                                                            #>> delete the masks target folder before splitting data
        shutil.rmtree(mask_output_folder)
        print(f" ✅ Successfully deleted existing folder: {mask_output_folder}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {mask_output_folder}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()


    os.makedirs(xray_train_folder, exist_ok=True)                                                                   #>> create the 3 subfolders for the splitted xray data
    os.makedirs(xray_validation_folder, exist_ok=True)
    os.makedirs(xray_test_folder, exist_ok=True)
    os.makedirs(mask_train_folder, exist_ok=True)                                                                   #>> create the 3 subfolders for the splitted masks data
    os.makedirs(mask_validation_folder, exist_ok=True)
    os.makedirs(mask_test_folder, exist_ok=True)                                                
    
    try:
        print(f"--- splitting in training set: {len(train_files)} files ({split_factor['train'] * 100}%) \
        validation set: {len(validation_files)} files ({split_factor['validation'] * 100}%)     \
        test set: {len(test_files)} files ({split_factor['test'] * 100}%)")
        for filename in train_files:
            shutil.copy(os.path.join(xray_input_folder, filename), os.path.join(xray_train_folder, filename))       #>> Copy the 3 train file sets to their respective new folders
            shutil.copy(os.path.join(mask_input_folder, filename), os.path.join(mask_train_folder, filename))
          
        for filename in validation_files:            
            shutil.copy(os.path.join(xray_input_folder, filename), os.path.join(xray_validation_folder, filename))  #>> Copy the 3 validation file sets to their respective new folders
            shutil.copy(os.path.join(mask_input_folder, filename), os.path.join(mask_validation_folder, filename))                       
                           
        for filename in test_files:
            shutil.copy(os.path.join(xray_input_folder, filename), os.path.join(xray_test_folder, filename))        #>> Copy the 3 test file sets to their respective new folders
            shutil.copy(os.path.join(mask_input_folder, filename), os.path.join(mask_test_folder, filename))                                                                               
  
        success1 = True
    except Exception as e:
        success1 = False
        print(f" ❌ Failure during file copy: {e}")

    if success1:
        print(f" ✅ Success for synchronous splitting operation on folders: {xray_input_folder} \n {' '*57} {mask_input_folder} ")
        print(f"  data stored in: {xray_output_folder} and: {mask_output_folder}")
    else:
        print(f" ❌ Failure! splitting data set of folders: {xray_input_folder} \n {' '*47} {mask_input_folder} ")
    return(success1)





