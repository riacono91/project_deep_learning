"""
# project: cov-19
# project mentor: 
# project team: Rita, Nizar, Stephen
# project kick off: 2025-08-11
# verion: 2025-08-22 
# Type: function
# Task: source file contains functions to do check and clean operations on all pictures given in a folder-node:
# a) function check_coherence: whether the numnber of pictures in the subfolder "masks", subfolder "xray" and the corresponding metadata list is the same.
# b) function check_pixels_blackwhite:  checks whether all pixels of the masks pictures are really black&white only
# c) function print_duplicates:  enables the well readable printing of the found duplicates
# d) function check_duplicates: checks whether in a folder there are duplicate pictures via hash comparison
# e) function delete_duplicates_on_folders: deletes duplicate images directly in the same folder > dangerous
# f) function copy_non_duplicates:  copies ALL items in a given folder to another given folder WITHOUT the duplicates
# g) 
# h)
#
# variables section: -------------------------------------------------------------------------------------------------------
# 
# remark section: ----------------------------------------------------------------------------------------------------------
# We have 4 main sub folders with : COVID, Lung_Opacitiy, Normal, and Viral Pneumonia.  So the categorization seems to be pre done
# BUT we have a list of metadata where each picture comes from and the pre processed masks data for each category as well
# 
#
"""
import pandas as pd
import numpy as np
import os                                                                       #>> lib to interact with the OP-system, creating directories, listing files etc > pip install opencv-python
import cv2                                                                      #>> lib Reading/writing images, resizing, handling images as NumPy arrays
import hashlib                                                                  #>> creating unique fingerprints of files
import shutil                                                                   #>> lib for higher-level file operations, copying and deleting entire directories etc


def check_coherence(xray_folder, masks_folder, metadata_df):
    """
    # Checks if the number of X-ray images, masks, and metadata entries are consistent
    # xray_folder= the complete path where the xray pictures can be found
    # masks_folder= the complete path where the metas pictures can be found
    # metadata_df= the DataFrame of the corresponding meta data
    # success1= bool value, whether the function completed the task successful(True)
    #
    # returns: success1 and the resolution value for the xrays and for the masks
    """
    success1= False
    # Get file counts from the folders
    xray_files = [f for f in os.listdir(xray_folder) if os.path.isfile(os.path.join(xray_folder, f))]
    mask_files = [f for f in os.listdir(masks_folder) if os.path.isfile(os.path.join(masks_folder, f))]

    # Get file count from metadata for the specific category
    metadata_count = len(metadata_df)

    print(f"--- starting Coherence Check for metadata entries")
    print(f" X-ray images found: {len(xray_files)}   Mask images found:  {len(mask_files)} Metadata entries:   {metadata_count}")

    if len(xray_files) == len(mask_files) and len(xray_files) == metadata_count:
        print(f" ✅ Data coherence check passed! All counts are consistent.")
        success1= True
    else:
        print(f" ❌ Data coherence check failed! Counts do not match")
    return(success1)

def check_pixels_blackwhite(folder_path):
    """
    # Checks if mask images contain only black (0) and white (255) pixels
    # folder_path= the path in which the images are that have to be checked
    # inconsistent_masks= contains the files with the inconsistent masks images that have been found
    # success1= bool value, whether the function completed the task successful(True)
    #
    # returns: success1
    """
    success1= False
    files = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg'))]
    print(f"\n--- starting Mask Pixel Check for '{folder_path}' ---")
    
    inconsistent_masks = []
    for file_name in files:
        img_path = os.path.join(folder_path, file_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        unique_pixels = np.unique(img)
        invalid_pixels = [p for p in unique_pixels if p not in [0, 255]]                                        #>> Check for pixel values other than 0 or 255

        if invalid_pixels:
            inconsistent_masks.append(file_name)

    if inconsistent_masks:
        print(f" ❌ Attention: this files have pixel values other than black&white:")
        for mask in inconsistent_masks:
            print(f"  - {mask}")
    else:
        print(f" ✅ pixel check passed! All tested files contain only black and white pixels.")
        success1= True
    return(success1, inconsistent_masks)

def print_duplicates(duplicates_dict):
    """
    # helper function to print the duplicates dictionary in a readable format
    # duplicates_dict= the dictonary containing the duplicate images
    #  
    # returns: nothing
    """
    if not duplicates_dict:
        return        
    for hash_value, file_list in duplicates_dict.items():
        print(f"\n--- Duplicate Set (Hash: {hash_value[:10]}...) ---")
        for filename in file_list:
            print(f"  - {filename}")
    print("--------------------------------------------------")
    return()

def check_duplicates(folder_path):
    """
    # Checks the folder folder_path for duplicate files based on their SHA256 hash
    # returns:  success1 and dictionary of the found duplicate files
    #
    # # variables section: -------------------------------------------------------------------------------------------------------
    # folder_path= the path in which the category subfolders are in which to look for duplicates
    # success1= bool value, whether the function completed the task successful(True)
    #
    # remark section: ----------------------------------------------------------------------------------------------------------    
    # 
    #
    """
    success1= False
    print(f"--- starting Duplicate Check for: {' '*10}{folder_path} ")
    hashes = {}
    duplicates = {}    
    files = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]                    #>> create a list of all files in this folder_path
    for filename in files:                                                                                          #>> for all files in list "files"
        filepath = os.path.join(folder_path, filename)       
        hasher = hashlib.sha256()                                                                                   #>> cryptographic hash (SHA256) for reliable duplicate detection
        
        with open(filepath, 'rb') as f:
            while True:                                                                                             #>> Read the file in chunks (4096) to handle large files efficiently
                chunk = f.read(4096)
                if not chunk:
                    break
                hasher.update(chunk)        
        file_hash = hasher.hexdigest()

        if file_hash in hashes:
            if file_hash not in duplicates:
                duplicates[file_hash] = [hashes[file_hash]]
            duplicates[file_hash].append(filename)
            print(f"  - DUPLICATE FOUND: {filename:<40} is a duplicate of:   {hashes[file_hash]}")
        else:
            hashes[file_hash] = filename
    if not duplicates:
        print(" ✅ No duplicate files found.")
        success1= True
    else:
        print(f" ❌ Attention! {len(duplicates)} duplicate sets found.")
    return (success1, duplicates)

def delete_duplicates_on_folders(duplicates_dict, xray_folder, masks_folder, metadata_df, meta_column_name):
    """
    # Deletes all (1 or more) duplicates from the X-ray and mask folders, AND creates a new metadata file where those duplicate rows are deleted too
    # Attention it deletes all the duplicates directly inside the original folders
    # function not used at the moment
    # duplicates_dict= the dictonary containing the duplicate images
    # xray_folder= the complete path where the xray pictures can be found
    # masks_folder= the complete path where the metas pictures can be found
    # metadata_df= the DataFrame of the corresponding meta data
    # meta_column_name= exact name of the column in metadata files where the pic name is stored
    # success1= bool value, whether the function completed the task successful(True)
    #
    # returns:  success1 and the cleaned metadata file
    """
    success1= True                                                                                  #>> for this function start with check boolean True
    if not duplicates_dict:
        print("No duplicates to delete")
        success1= True
        return metadata_df
    total_deleted = 0
    # Create a new, filtered DataFrame to build the cleaned metadata
    cleaned_metadata_df = metadata_df.copy()

    for file_list in duplicates_dict.values():
        # The first entry[0](file) in the list is considered the "original" to keep
        files_to_delete = file_list[1:]

        for filename in files_to_delete:
            xray_filepath = os.path.join(xray_folder, filename)
            mask_filepath = os.path.join(masks_folder, filename)

            # Delete the X-ray file
            try:
                os.remove(xray_filepath)
                print(f"  - Deleted X-ray: {filename}")
                total_deleted += 1
            except OSError as e:
                print(f"Error deleting X-ray file {filename}: {e.strerror}")
                success1= False

            # Delete the mask file
            try:
                os.remove(mask_filepath)
                print(f"  - Deleted mask:  {filename}")
            except OSError as e:
                print(f"Error deleting mask file {filename}: {e.strerror}")
                success1= False

            # Delete the corresponding entry in the metadata DataFrame
            cleaned_metadata_df = cleaned_metadata_df[cleaned_metadata_df[meta_column_name] != filename]
            print(f"  - Deleted metadata entry for: {filename}")
    
    print(f"\nSuccessfully deleted {total_deleted} duplicate entries.")
    if not success1: success1= True
    return (success1, cleaned_metadata_df)

def copy_non_duplicates(duplicates_dict, data_name1, IN_folder, OUT_folder):
    """
    # copies all content of the data with the name data_name1 in the IN_folder to 
    # to the OUT_folder but WITHOUT all the duplicates given in duplicates_dict
    # duplicates_dict= the dictonary containing the duplicate images
    # data_name1= string with the name of the date type (xrays, masks, etc.) that has to be copied
    # IN_folder= complete folder name from where to copy the data from
    # OUT_folder= complete folder name to which the data has to be copied
    # success1= bool value, whether the function completed the task successful(True)
    #
    # returns:  success1 and the list of NON duplicate files in the folder IN_folder
    """
    copied_files= 0                                                                                                 #>> check counter for files copied in for loop
    success1= False
    all_files = [f for f in os.listdir(IN_folder) if os.path.isfile(os.path.join(IN_folder, f))]                    #>> create list of all files in IN_folder
    duplicate_files = []
    for file_list in duplicates_dict.values():                                                                      #>> extract a clean list of all duplicates from the dictionary
        duplicate_files.extend(file_list[1:])

    non_duplicate_files = [f for f in all_files if f not in duplicate_files]                                        #>> create new list with all NON duplicate pics

    # if not exist: create the path to the duplicate FREE data --------------------------------------------------------------------------
    os.makedirs(OUT_folder, exist_ok=True)
   
    # copy all data from IN_folder to OUT_folder WITHOUT any duplicates --------------------------------------------------------------
    print(f"{'>'*10} Copying non-duplicate: {data_name1} files to folder: {OUT_folder}")        
    for filename in non_duplicate_files:                                                                            #>> Copy only the non-duplicate files 
        shutil.copy(os.path.join(IN_folder, filename), OUT_folder)
        copied_files += 1
      
    if (len(non_duplicate_files) == copied_files):                                                                  #>> safety check for copy success
        print(f" ✅ all: {len(non_duplicate_files)} files successfully copied")
        success1= True
    else:
        print(f" ❌ file copy went wrong! from {len(non_duplicate_files)} only {copied_files} have been copied\n")
    return (success1, non_duplicate_files)



def check_duplicates2(folder_path, categories1=None, subf_name=None):
    """
    # Checks the folder folder_path for duplicate files based on their SHA256 hash.
    # When categories1 and the name of the subfolders subf_name is provided, it performs a cross-category search.
    #
    # Returns:
    #    success1 (bool): True if the function completed successfully.
    #    duplicates (dict): A dictionary of found duplicate files.
    """
    success1 = False
    hashes = {}
    duplicates = {}    
    all_files = []    
    if categories1:                                                                                                     #>> if categories are provided, then to cross-category-check       
        for category_name in categories1.values():                                                                      #>> for all given categories
            #print("category_name: ", category_name)
            category_path = os.path.join(folder_path, category_name)                                                    #>> build path to category 
            print(f"{'>'*10} collecting all files for cross-category duplicate check for: {category_name}")
            if subf_name:                                                                                               #>> if subfolder name is given
                subfolder_path = os.path.join(category_path, subf_name)                                                 #>> create complete path to subfolder
                if os.path.isdir(subfolder_path):
                    for filename in os.listdir(subfolder_path):                                                         #>> for all files in given subfolder
                        filepath = os.path.join(subfolder_path, filename)                                               #>> build list of file paths to all files in this subfolder
                        if os.path.isfile(filepath):                                                                    #>> if it is a valid file 
                            all_files.append(filepath)                                                                  #>> append this file path to the list all_files
                else:
                    print(f"Warning: Subfolder '{subfolder_path}' not found >> skip it")
            else:
                print(f" ❌ Warning: 'subf_name' not provided! Can not cross-check: {category_name}")                   #>> if subf_name has not been provided then it can not cross-check
    else:                                                                                                               #>> if NO categories are given, then just check in folder_path
        print(f"{'>'*10} Performing single-folder duplicate check on folder: {folder_path}")
        for filename in os.listdir(folder_path):                                                                        #>> for all files in given subfolder
            filepath = os.path.join(folder_path, filename)                                                              #>> build list of file paths to all files in this folder
            if os.path.isfile(filepath):
                all_files.append(filepath)                                                                              #>> append this file path to the list all_files

    print(f"{'>'*10} Collected: {len(all_files)} files to check. Check begins now:")
    
    for filepath in all_files:                                                                                          #>> iterates over full file paths
        filename = os.path.basename(filepath)                                                                           #>> extract the file name from the whole path name
        hasher = hashlib.sha256()                                                                                       #>> instantiate the hasher        
        try:
            with open(filepath, 'rb') as f:
                while True:
                    chunk = f.read(4096)                                                                                #>> Read the file in chunks (4096Bytes) to handle large files efficiently
                    if not chunk:                                                                                       #>> if no further chunk is there > the whole file has been read
                        break
                    hasher.update(chunk)                                                                                #>> update the hash of the file(image) chunk by chunk
            file_hash = hasher.hexdigest()                                                                              #>> finally build the hash for the whole file
        except IOError:
            print(f"Error: Could not read file '{filepath}'. Skipping.")
            continue

        if file_hash in hashes:                                                                                         #>> check whether the file hash is already in the hashes dictionary, if so it is a duplicate
            if file_hash not in duplicates:                                                                             #>> if this hash is not already in the duplicates list, then it is the first duplicate found              
                duplicates[file_hash] = [hashes[file_hash]]                                                             #>> for each found duplicate store ONE time its hash code                                                            
            duplicates[file_hash].append(filepath)                                                                      #>> store the full path of the duplicate in list duplicates for later printing
            print(f"  - DUPLICATE FOUND: '{filepath}' is a duplicate of '{hashes[file_hash]}'")
        else:                                                                                                           #>> if not, then add this hash to the hashes dictionary
            hashes[file_hash] = filepath

    if not duplicates:
        print(f" ✅ No duplicate files found")
        success1 = True
    else:
        print(f" ❌ Critical situation! This number of images: {len(duplicates)} are duplicate in DIFFERENT categories")    
    return (success1, duplicates)


def check_outliers(folder_path, brightness_threshold=(30, 220), contrast_threshold=(0.1, 0.9), move_outliers=True):
    """
    ##Checks a folder for images whose brightness or contrast is outside of a defined range.
    #
    # returns: a tuple containing:
    #   - success: bool value, whether the function completed the task successful (True)
    #   - outliers: a dictionary of the found outlier files, categorized by the type of outlier.
    #
    # # variables section: -------------------------------------------------------------------------------------------------------
    # folder_path: the path to the folder to check for outliers
    # brightness_threshold: a tuple (min_brightness, max_brightness) to define the acceptable range. 
    #                       Brightness is calculated as the average pixel value (0-255).
    # contrast_threshold: a tuple (min_contrast, max_contrast) to define the acceptable range.
    #                       Contrast is calculated based on the standard deviation of pixel values (normalized to 0-1)
    # move_outliers= bool value, if True the outlier files will be moved to a subfolder "outliers" in folder_path
    # success: bool value, whether the function completed the task successful (True)
    #
    # remark section: ----------------------------------------------------------------------------------------------------------
    # This function uses OpenCV to calculate brightness and contrast. 
    # Brightness is the mean pixel value, and contrast is the standard deviation.
    # These metrics are a good general indicator for image quality, but might not catch 
    # all subjective issues.
    """
    success = False
    print(f"--- starting Outlier Check for: {' ' * 10}{folder_path} ")
    outliers = {'low_brightness': [], 'high_brightness': [], 'low_contrast': [], 'high_contrast': []}                               #>> dictionary to store outlier filenames by type

    outlier_dir = os.path.join(folder_path, 'outliers')                                                                             #>> define the path to the outlier directory
    
    if move_outliers:
        # Create the outlier directory if it doesn't exist
        os.makedirs(outlier_dir, exist_ok=True)
        print(f"--- INFO: Outlier files will be moved to: {outlier_dir}")

    files = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]                                    #>> list all files in the given folder_path    
    for filename in files:                                                                                                          #>> iterate over all files in the folder                                     
        filepath = os.path.join(folder_path, filename)        
        try:
            image = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)                                                                      #>> read the image in grayscale mode                        
            
            if image is None:                                                                                                       #>> if the image could not be read (None), skip it          
                continue                
            brightness = np.mean(image)                                                                                             #>> calculate brightness > mean pixel value (0-255)                              
            contrast = np.std(image)                                                                                                #>> calculate contrast > standard deviation of pixel values (0-255)             
            normalized_contrast = contrast / 255.0                                                                                  #>> normalize contrast to range 0-1
            is_outlier = False                                                                                                      #>> flag to indicate if the image is an outlier

            if brightness < brightness_threshold[0]:                                                                                #>> check whether brightness is outside of the defined range
                outliers['low_brightness'].append(filename)
                print(f" - OUTLIER FOUND: {filename:<40} is too dark. Brightness: {brightness:.2f}")
                is_outlier= True
            elif brightness > brightness_threshold[1]:
                outliers['high_brightness'].append(filename)
                print(f" - OUTLIER FOUND: {filename:<40} is too bright. Brightness: {brightness:.2f}")
                is_outlier= True         
            if normalized_contrast < contrast_threshold[0]:                                                                         #>> check whether contrast is outside of the defined range
                if filename not in outliers['low_contrast']:                                                                        #>> Avoid duplicate entries if already flagged with brightness issue
                    outliers['low_contrast'].append(filename)
                    print(f" - OUTLIER FOUND: {filename:<40} has low contrast. Contrast: {normalized_contrast:.2f}")
                    is_outlier= True
            elif normalized_contrast > contrast_threshold[1]:
                if filename not in outliers['high_contrast']: # Avoid duplicate entries
                    outliers['high_contrast'].append(filename)
                    print(f" - OUTLIER FOUND: {filename:<40} has high contrast. Contrast: {normalized_contrast:.2f}")
                    is_outlier= True
        
              # 
            if is_outlier and move_outliers:                                                                                        #>> if it is an outlier and move_outliers is True, then move the file to outlier subfolder
                destination_path = os.path.join(outlier_dir, filename)
                shutil.move(filepath, destination_path)
                print(f"--- Outlier: {filename} moved to: {outlier_dir}")
                            
        except Exception as e:                                                                                                      #>> image could not be processed
            print(f" - SKIPPING FILE: {filename:<40} - Could not process image. Error: {e}")
            continue

    total_outliers = sum(len(v) for v in outliers.values())
    if total_outliers == 0:
        print(" ✅ No outlier images found")
        success = True
    else:
        print(f" ❌ Attention! {total_outliers} outlier images found. Decide what to do!")
        
    return (success, outliers)