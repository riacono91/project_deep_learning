"""
# project: cov-19
# project mentor: 
# project team: Rita, Nizar, Stephen
# project kick off: 2025-08-11
# verion: 2025-08-18_1 
# Type: function
# Task: this function cross checks for a given folder-node:
# a) whether the numnber of pictures in the subfolder "masks", subfolder "xray" and the corresponding metadata list is the same.
# b) checks for duplicate pictures
#
# variables section: -------------------------------------------------------------------------------------------------------
# xray_folder= the complete path where the xray pictures can be found
# masks_folder= the complete path where the metas pictures can be found
# metadata_df= the DataFrame of the corresponding meta data
# function returns the resolution value for the xrays and for the masks
#
# remark section: ----------------------------------------------------------------------------------------------------------
# We have 4 main sub folders with : COVID, Lung_Opacitiy, Normal, and Viral Pneumonia.  So the categorization seems to be pre done. 
# BUT we have a list of metadata where each picture comes from and the pre processed masks data for each category as well. 
# 
#
"""
#
import os
import cv2
import pandas as pd
import numpy as np
import hashlib

def check_coherence(xray_folder, masks_folder, metadata_df):
    """
    Checks if the number of X-ray images, masks, and metadata entries are consistent.
    """
    # Get file counts from the folders
    xray_files = [f for f in os.listdir(xray_folder) if os.path.isfile(os.path.join(xray_folder, f))]
    mask_files = [f for f in os.listdir(masks_folder) if os.path.isfile(os.path.join(masks_folder, f))]

    # Get file count from metadata for the specific category
    metadata_count = len(metadata_df)

    print(f"--- Coherence Check for metadata entries")
    print(f"X-ray images found: {len(xray_files)}")
    print(f"Mask images found:  {len(mask_files)}")
    print(f"Metadata entries:   {metadata_count}")

    if len(xray_files) == len(mask_files) and len(xray_files) == metadata_count:
        print("✅ Data coherence check passed! All counts are consistent.")
    else:
        print("❌ Data coherence check failed! Counts do not match.")
    return()

def check_mask_pixels(folder_path):
    """
    Checks if mask images contain only black (0) and white (255) pixels.
    """
    files = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg'))]

    print(f"\n--- Mask Pixel Check for '{folder_path}' ---")
    
    inconsistent_masks = []
    for file_name in files:
        img_path = os.path.join(folder_path, file_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        # Check for pixel values other than 0 or 255
        unique_pixels = np.unique(img)
        invalid_pixels = [p for p in unique_pixels if p not in [0, 255]]

        if invalid_pixels:
            inconsistent_masks.append(file_name)

    if inconsistent_masks:
        print("❌ Mask pixel check failed! Invalid pixel values found in:")
        for mask in inconsistent_masks:
            print(f"  - {mask}")
    else:
        print("✅ Mask pixel check passed! All masks contain only black and white pixels.")
    return()

def print_duplicates(duplicates_dict):
    """
    helper function to print the duplicates dictionary in a readable format.
    """
    if not duplicates_dict:
        return        
    for hash_value, file_list in duplicates_dict.items():
        print(f"\n--- Duplicate Set (Hash: {hash_value[:10]}...) ---")
        for filename in file_list:
            print(f"  - {filename}")
    print("--------------------------------------------------")

def check_duplicates(folder_path):
    """
    Checks a folder for duplicate files based on their SHA256 hash.
    Returns a dictionary of duplicate files.
    """
    print(f"\n--- Duplicate Check for '{folder_path}' ---")
    hashes = {}
    duplicates = {}    
    files = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]

    for filename in files:
        filepath = os.path.join(folder_path, filename)
        
        # Use a cryptographic hash (SHA256) for reliable duplicate detection
        hasher = hashlib.sha256()
        
        # Read the file in chunks to handle large files efficiently
        with open(filepath, 'rb') as f:
            while True:
                chunk = f.read(4096)
                if not chunk:
                    break
                hasher.update(chunk)        
        file_hash = hasher.hexdigest()

        if file_hash in hashes:
            if file_hash not in duplicates:
                duplicates[file_hash] = [hashes[file_hash]]
            duplicates[file_hash].append(filename)
            print(f"  - DUPLICATE FOUND: '{filename}' is a duplicate of '{hashes[file_hash]}'")
        else:
            hashes[file_hash] = filename
    if not duplicates:
        print("✅ No duplicate files found.")
    else:
        print(f"❌ Duplicate check failed! {len(duplicates)} duplicate sets found.")

    return duplicates

def delete_duplicates(duplicates_dict, xray_folder, masks_folder, metadata_df):
    """
    Deletes all (1 or more) duplicates the X-ray and mask folders, AND creates a new metadata file where those duplicate rows are deleted too
    Attention it deletes all the duplicates directly inside the original folders
    function not used at the moment
    it returns a the cleaned metadata file
    """
    if not duplicates_dict:
        print("No duplicates to delete. Exiting.")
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

            # Delete the mask file
            try:
                os.remove(mask_filepath)
                print(f"  - Deleted mask:  {filename}")
            except OSError as e:
                print(f"Error deleting mask file {filename}: {e.strerror}")

            # Delete the corresponding entry in the metadata DataFrame
            cleaned_metadata_df = cleaned_metadata_df[cleaned_metadata_df['FILE NAME'] != filename]
            print(f"  - Deleted metadata entry for: {filename}")
    
    print(f"\nSuccessfully deleted {total_deleted} duplicate entries.")
    return cleaned_metadata_df


# --- Main of the data pre check --------------------------------------------------------------------------------------------
def data_precheck1(xray_folder, masks_folder, metadata_df ):
    # Perform all checks for THIS given data paths and category
    
    # Check 1: Coherence
    check_coherence(xray_folder, masks_folder, metadata_df)

    # Check 2: that all masks pictures contain black and white only
    check_mask_pixels(masks_folder)

    return()

