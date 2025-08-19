"""
# project: cov-19
# project mentor: 
# project team: Rita, Nizar, Stephen
# project kick off: 2025-08-11
# verion: 2025-08-18_1 
# Type: Main
# Task: this is the main program for the covid-19 xray detection project
#
# variables section: -------------------------------------------------------------------------------------------------------
#
#
# remark section: ----------------------------------------------------------------------------------------------------------
# all the xray etc. data used for this project are based on this two articles:
#
# -M.E.H. Chowdhury, T. Rahman, A. Khandakar, R. Mazhar, M.A. Kadir, Z.B. Mahbub, K.R. Islam, M.S. Khan, A. Iqbal, N. Al-Emadi, 
# M.B.I. Reaz, M. T. Islam, 
# “Can AI help in screening Viral and COVID-19 pneumonia?” IEEE Access, Vol. 8, 2020, pp. 132665 - 132676.
#
# -Rahman, T., Khandakar, A., Qiblawey, Y., Tahir, A., Kiranyaz, S., Kashem, S.B.A., Islam, M.T., Maadeed, S.A., Zughaier, S.M., 
# Khan, M.S. and Chowdhury, M.E., 2020. 
# Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection using Chest X-ray Images. arXiv preprint arXiv:2012.02238.
#
#
#
"""
#>> import everything from the src folder downward
from src import *
# import all neccessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import os
import shutil
import textwrap


# import all neccessary project functions
from src.data_check.data_precheck1 import data_precheck1
from src.data_check.data_precheck1 import check_duplicates
from src.data_check.data_precheck1 import print_duplicates
from src.data_check.online_data_download import online_data_download
from src.data_check.manipulate_pics import check_resolution
from src.data_check.manipulate_pics import resize_images
from src.data_check.manipulate_pics import normalize_images
#from src.data_check.data_precheck1 import delete_duplicates



# define the pathes to the raw and processed data -------------------------------------------------------------------------
dataset_name = r"tawsifurrahman/covid19-radiography-database"
base_path_download= r"./data/raw/"                                               #>> base path for the downloaded original zip data, r for raw format
base_path_raw_data = r"./data/raw/COVID-19_Radiography_Dataset"                  #>> base path to the RAW data
pic_categories = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]         #>> what categories of pics are there (names of folders)
pic_subf_xrays= "images"                                                        # in which local subfolder are the xrays
pic_subf_masks= "masks"                                                         # in which local subfolder are the masks of the xrays
metadata_files = ["COVID.metadata.xlsx", "Lung_Opacity.metadata.xlsx", "Normal.metadata.xlsx", "Viral Pneumonia.metadata.xlsx"]
meta_column_name= "FILE NAME"                                                   #>> exact name of the column in metadata files where the pic name is stored
base_path_processed_data = r"./data/processed"                                   #>> base path to the pre PROCESSED data
base_path_resized = r"./data/resized"                                           #>> base path to the resized picture data
base_path_normalized= r"./data/normalized"                                      #>> base path to the normalized picture data

# select the modules of data preprocessing that shall be executed ---------------------------------------------------------
reload_data= False                              #>> switches the data reload from kaggle on=True or off=False
do_data_precheck= False                         #>> switches the data pre check on=True or off=False
copy_data1= False                               #>> switches the data copying from raw folders to the processed folders on=True or off
resize_resolution= True                        #>> switches the picture resolution resize function on=True or off
normalize_pics= True                            #>> switches the xray normalization function on=True or off

# in case fresh download of kaggle cov-19 data is neccessary, download the latest data set directly from kaagle
if reload_data:
    success1= False
    start_time3 = time.time()
    success1= online_data_download(base_path_download, dataset_name)
    if not success1:
        print("❌ Download of new raw data failed. Exiting the program.")
        exit()
    end_time3 = time.time()
    print(f"✅ the download of the new raw data took: {(end_time3 - start_time3):.4f} seconds.")
else:
    print(f"\n ❌ Online download of raw data is switched off, set 'reload_data=True' if needed")
    
# From here starts the real program ---------------------------------------------------------------------------------------------------------
#if __name__ == "__main__":
start_time = time.time()

# 1. Organize Data: Structure your folders to clearly separate sick and non-sick patients  >> data is already categorized

# 2. check basic parameters for each given picture category ---------------------------------------------------------------------------------
if do_data_precheck:                                                                                                #>> if data precheck is wanted
    correct_res= []                                                                                                 #>> flag list whether the resolution is equal or not                                                                                             
    for kk, category in enumerate(pic_categories):
        start_time5 = time.time() 
        print(f"\n{'='*50} Beginning checks for category: {category} ")
        xray_folder_raw = os.path.join(base_path_raw_data, category, pic_subf_xrays)                                #>> build the paths to the data
        masks_folder_raw = os.path.join(base_path_raw_data, category, pic_subf_masks)
        metadata_file= os.path.join(base_path_raw_data, metadata_files[kk])
        try:
            metadata_df = pd.read_excel(metadata_file)                                                              #>> load corresponding metadata file
        except FileNotFoundError:
            print(f"❌ Error: The metadata file '{metadata_file}' was not found. Please update the path in the script.")
            exit()   
        
        data_precheck1(xray_folder_raw, masks_folder_raw, metadata_df )                                             #>> call the precheck function
        end_time5 = time.time()
        print(f"the pre check for {category} took: {(end_time5 - start_time5):.4f} seconds.")
    else:
        print(f"\n ❌ data precheck is switched off, set 'do_data_precheck=True' if needed") 

# 3. check for duplicates AND copy the preprocessed data to the processed files folders --------------------------------------------------------
if copy_data1:
    for kk, category in enumerate(pic_categories):
        start_time2 = time.time()
        print(f"\n{'>'*50} searching for duplicates in the raw data of: {category}")
        xray_folder_raw = os.path.join(base_path_raw_data, category, pic_subf_xrays)
        masks_folder_raw = os.path.join(base_path_raw_data, category, pic_subf_masks)
        metadata_file= os.path.join(base_path_raw_data, metadata_files[kk])
        try:
            metadata_df = pd.read_excel(metadata_file)                                                              #>> load corresponding metadata file
        except FileNotFoundError:
            print(f"❌ Error: The metadata file '{metadata_file}' was not found. "
                "Please update the path in the script.")
            exit()
        start_time6 = time.time()
        duplicates= check_duplicates(masks_folder_raw)                                                              #>> check for duplicates and store them
        end_time6 = time.time()
        print(f"the check for duplicates for {category} took: {(end_time6 - start_time6):.4f} seconds.")
        
        all_files = [f for f in os.listdir(masks_folder_raw) if os.path.isfile(os.path.join(masks_folder_raw, f))]  #>> create list of all raw files
        duplicate_files = []
        for file_list in duplicates.values():                                                                       #>> extract a clean list of all duplicates from the dictionary
            duplicate_files.extend(file_list[1:])

        non_duplicate_files = [f for f in all_files if f not in duplicate_files]                                    #>> create new list with all NON duplicate pics

        # Define and create the paths to the PROCESSED data --------------------------------------------------------------------------
        xray_folder_processed = os.path.join(base_path_processed_data, category, pic_subf_xrays)
        masks_folder_processed = os.path.join(base_path_processed_data, category, pic_subf_masks)
        os.makedirs(xray_folder_processed, exist_ok=True)
        os.makedirs(masks_folder_processed, exist_ok=True)

        # copy all data from raw to processed folders WITHOUT any duplicates ---------------------------------------------------------
        print(f"{'>'*10} Copying non-duplicate XRAY files to processed folder: {xray_folder_processed}")        
        for filename in non_duplicate_files:                                                                            #>> Copy only the non-duplicate files 
            shutil.copy(os.path.join(xray_folder_raw, filename), xray_folder_processed)
        
        print(f"{'>'*10} Copying non-duplicate MASKS files to processed folder: {masks_folder_processed}")        
        for filename in non_duplicate_files:                                                                            #>> Copy only the non-duplicate files 
            shutil.copy(os.path.join(masks_folder_raw, filename), masks_folder_processed)
        
        cleaned_metadata_df = metadata_df[metadata_df[meta_column_name].isin(non_duplicate_files)]                      #>> create new metadata DataFrame without any duplicates
        new_metadata_file= os.path.join(base_path_processed_data, metadata_files[kk].split('.')[0] + '_cleaned.xlsx')   #>> path + filename for cleaned Metadata file
        print(f"{'>'*10} Copying cleaned Metafile to processed folder: {new_metadata_file}")
        cleaned_metadata_df.to_excel(new_metadata_file, index=False)                                                    #>> save the cleaned DataFrame to a new Excel file

        end_time2 = time.time()
        print(f"The folder copy from raw to processed for {category} took: {(end_time2 - start_time2):.4f} seconds.")
else:
    print(f"\n ❌ duplicates check and data copying is switched off, set 'copy_data1=True' if needed")   
   
# 4. check resolution, resize pics if neccessary and copy directly to a new sub folder of processed data
if resize_resolution:
    correct_res= []                                                                                             #>> flag list whether the resolution is equal or not
    for mm, category in enumerate(pic_categories):
        start_time7 = time.time()
        print(f"\n{'>'*10} starting the resolution check and resizing of masks and xrays for: {category}        Go! and fetch a coffee!")
        xray_folder_processed = os.path.join(base_path_processed_data, category, pic_subf_xrays)                #>> construct the paths
        masks_folder_processed = os.path.join(base_path_processed_data, category, pic_subf_masks)        
        resol_xrays= check_resolution(xray_folder_processed)                                                    #>> check the resolution of the xrays
        resol_masks= check_resolution(masks_folder_processed)                                                   #>> check the resolution of the masks

        xray_folder_resized = os.path.join(base_path_resized, category, pic_subf_xrays)                         #>> construct the paths to resized pics
        masks_folder_resized = os.path.join(base_path_resized, category, pic_subf_masks)

        if resol_xrays == resol_masks:                                                                          #>> if resolution is same
            print(f"\n ✅ resolution of masks and xrays of data set: {category} are EQUAL")
            shutil.copytree(xray_folder_processed, xray_folder_resized, dirs_exist_ok=True)
            shutil.copytree(masks_folder_processed, masks_folder_resized, dirs_exist_ok=True)
            print("✅ Copied files to the 'resized' folder.")
            correct_res.append(False)
        elif resol_xrays is not None and resol_masks is not None:                                               #>> Downsize the higher resolution to match the lower one
            target_resolution = min(resol_xrays, resol_masks)
            print(f" ❌ The resolution of xrays and masks for {category} differ! X-rays: {resol_xrays} Masks: {resol_masks} ")                          
            print(f"\nresizing xrays and masks of {category} to a uniform resolution of {target_resolution}")
            resize_images(xray_folder_processed, xray_folder_resized, target_resolution)
            resize_images(masks_folder_processed, masks_folder_resized, target_resolution)
        else:                                                                                                   #>> if something went wrong
            print(f"\n ❌ Skipping resizing for {category} due to inconsistent resolutions.")
                                                                                
        end_time7 = time.time()
        print(f"resizing of all pictures of {category} took: {(end_time7 - start_time7):.4f} seconds.")   
else:
    print(f" ❌ Image resolution check and harmonization is switched off, set 'resize_resolution=True' if needed") 

# 5. normalize (scale the pixel values from 0 to 1) for better model training
"""
if normalize_pics:                                                                                              #>> if normalization is wanted
    for mm, category in enumerate(pic_categories):
        start_time8 = time.time()
        print(f"\n{'>'*10} starting the normalization of the xrays for: {category} Go! and fetch a coffee!")
        xray_folder_resized = os.path.join(base_path_resized, category, pic_subf_xrays)                         #>> construct the paths
        masks_folder_resized = os.path.join(base_path_resized, category, pic_subf_masks)        
        normalize_images(xray_folder_resized, xray_folder_normalized)                                           #>> normalize the xrays
        
        xray_folder_normalized = os.path.join(base_path_normalized, category, pic_subf_xrays)                   #>> construct the paths to normalized pics
        masks_folder_normalized = os.path.join(base_path_normalized, category, pic_subf_masks)

        shutil.copytree(xray_folder_resized, xray_folder_normalized, dirs_exist_ok=True)
        shutil.copytree(masks_folder_resized, masks_folder_normalized, dirs_exist_ok=True)
        print(f" ✅ Copied files to the 'normalized' folders")
        end_time8= time.time()
        print(f"the normalization for {category} took: {(end_time8 - start_time8):.4f} seconds.")
    else:
        print(f"\n ❌ normalization is switched off, set 'normalize_pics=True' if needed") 
    
"""



end_time = time.time()
print(f"The whole program took {(end_time - start_time):.4f} seconds.")


"""
Normalization: Adjusting pixel values to a standard range (e.g., 0 to 1) to help the model learn more efficiently.

Data Augmentation: Creating new versions of your images by applying transformations like rotations or flips to make your model more robust.

Data Splitting: Dividing your dataset into training, validation, and test sets.

Create a Dataset: Use a library like tensorflow or pytorch to create a dataset that pairs each resized X-ray image 
with its corresponding resized mask and a label (sick/non-sick).

Split Data: Divide your dataset into three parts: a training set (for model training), a validation set (for tuning hyperparameters), 
and a test set (for final evaluation).

2. Model Architecture and Training
Implement Segmentation Model: Train a segmentation model (e.g., a U-Net) to learn to identify the lung area in the 
X-ray images using the masks as a guide. The model will output a segmented image that highlights the lungs.

Implement Classification Model: Train a classification model (e.g., a pre-trained ResNet or VGG model) to classify the segmented 
images as sick or non-sick.

Combine Models: Create a combined architecture. First, a picture is segmented, then the segmented picture is classified as sick or not sick.

Train the Combined Model: Train the combined model using the training set. Monitor the validation set to prevent overfitting. 
Use a proper loss function for classification tasks (e.g., binary_crossentropy for two classes).

3. Evaluation and Optimization
Evaluate on Test Set: After training, evaluate the model's performance on the unseen test set to get a realistic measure of its 
accuracy, precision, and recall.

Confusion Matrix: Use a confusion matrix to understand the types of errors your model is making (e.g., confusing sick patients 
for non-sick patients).

Visualize Results: Create visualizations that show the original X-ray image, the predicted mask, and the classification result to 
help you understand what the model is "seeing" and to find areas for improvement.

"""