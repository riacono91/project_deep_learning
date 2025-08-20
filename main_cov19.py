"""
# project: cov-19
# project mentor: 
# project team: Rita, Nizar, Stephen
# project kick off: 2025-08-11
# verion: 2025-08-20 
# Type: Main
# Task: this is the main program for the covid-19 xray detection project
#
# variables section: -------------------------------------------------------------------------------------------------------
#
#
# remark section: ----------------------------------------------------------------------------------------------------------
# copywrite: all the xray etc. data used for this project are based on this two articles:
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
import time                                                                     #>> lib enables a lot of time and timing functions
import os                                                                       #>> lib to interact with the OP-system, creating directories, listing files etc
import shutil                                                                   #>> lib for higher-level file operations, copying and deleting entire directories etc
# import textwrap                                                               #>> lib 


# import all neccessary project functions
from src.data_check.data_precheck1 import data_precheck1
from src.data_check.data_precheck1 import check_duplicates
from src.data_check.data_precheck1 import print_duplicates
from src.data_check.data_precheck1 import copy_non_duplicates
from src.data_check.online_data_download import online_data_download
from src.data_check.manipulate_pics import check_resolution
from src.data_check.manipulate_pics import resize_images
from src.data_check.manipulate_pics import normalize_images
#from src.data_check.data_precheck1 import delete_duplicates



# define the pathes to the raw and processed data -------------------------------------------------------------------------
dataset_name = r"tawsifurrahman/covid19-radiography-database"
base_path_download= r"./data/raw/"                                              #>> path node for the downloaded original zip data, r for raw format
base_path_raw_data = r"./data/raw/COVID-19_Radiography_Dataset"                 #>> path node to the RAW data
pic_categories = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]         #>> what categories of pics are there (names of folders)
pic_subf_xrays= "images"                                                        # in which local subfolder are the xrays
pic_subf_masks= "masks"                                                         # in which local subfolder are the masks of the xrays
metadata_files = ["COVID.metadata.xlsx", "Lung_Opacity.metadata.xlsx", "Normal.metadata.xlsx", "Viral Pneumonia.metadata.xlsx"]
meta_column_name= "FILE NAME"                                                   #>> exact name of the column in metadata files where the pic name is stored
base_path_preprocessed = r"./data/processed/PreProc"                            #>> path node to the PREprocessed data (1.step)
base_path_resized = r"./data/processed/resized"                                 #>> path node to the resized picture data (2.step)
base_path_normalized= r"./data/processed/normalized"                            #>> path node to the normalized picture data (3.step)
base_path_augmented= r"./data/processed/augmented"                              #>> path node to the created augmented picture data (4.step)
base_path_separated= r"./data/processed/separated"                              #>> path node to the created separated picture data (5.step)

# select the modules of data preprocessing that shall be executed ---------------------------------------------------------
reload_data= True                              #>> switches the data reload from kaggle on=True or off=False
do_data_precheck= True                         #>> switches the data pre check on=True or off=False
copy_data1= True                               #>> switches the data copying from raw folders to the processed folders on=True or off
resize_resolution= True                         #>> switches the picture resolution resize function on=True or off
normalize_pics= True                            #>> switches the xray normalization function on=True or off
augment_pics= True                             #>> switches the augmentation of the images on=True or off

# in case fresh download of kaggle cov-19 data is neccessary, download the latest data set directly from kaagle
if reload_data:
    success1= False
    start_time3 = time.time()
    success1= online_data_download(base_path_download, dataset_name)
    if not success1:
        print("❌ Download of new raw data failed. Exiting the program.")
        exit()
    else:
        print(" ✅ the Download of new raw data files was successful")
    end_time3 = time.time()
    print(f"{' '*20} the download of the new raw data took: {(end_time3 - start_time3):.4f} seconds.")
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
        print(f"{' '*20} the pre check for {category} took: {(end_time5 - start_time5):.4f} seconds.")
else:
    print(f"\n ❌ data precheck is switched off, set 'do_data_precheck=True' if needed") 

# 3. check for duplicates AND copy the preprocessed data to the choosen folder node --------------------------------------------------------
if copy_data1:
    for kk, category in enumerate(pic_categories):
        start_time2 = time.time()
        print(f"\n{'>'*50} searching for duplicates in the raw data of: {category}")
        xray_folder_raw = os.path.join(base_path_raw_data, category, pic_subf_xrays)
        masks_folder_raw = os.path.join(base_path_raw_data, category, pic_subf_masks)
        metadata_file= os.path.join(base_path_raw_data, metadata_files[kk])
        try:
            metadata_df = pd.read_excel(metadata_file)                                                                      #>> load corresponding metadata file
        except FileNotFoundError:
            print(f"❌ Error: The metadata file '{metadata_file}' was not found. "
                "Please update the path in the script.")
            exit()
        start_time6 = time.time()
        duplicates= check_duplicates(masks_folder_raw)                                                                      #>> check for duplicates and store them
        end_time6 = time.time()
        print(f"the check for duplicates for {category} took: {(end_time6 - start_time6):.4f} seconds\n")

        # Define and create the paths to the PRE-PROCESSED data ------------------------------------------------------------------------------------
        xray_folder_preprocessed = os.path.join(base_path_preprocessed, category, pic_subf_xrays)
        masks_folder_preprocessed = os.path.join(base_path_preprocessed, category, pic_subf_masks)
        new_metadata_file= os.path.join(base_path_preprocessed, metadata_files[kk].split('.')[0] + '_preproc.xlsx')    #>> path + filename for cleaned Metadata file
        
        # copy all xray data from the raw folder to the preprocessed folder  WITHOUT any duplicates ------------------------------------------------
        success1, non_duplicate_files= copy_non_duplicates(duplicates, "xrays", xray_folder_raw, xray_folder_preprocessed)
               
        # copy all xray data from the raw folder to the preprocessed folder  WITHOUT any duplicates ------------------------------------------------
        success1, non_duplicate_files= copy_non_duplicates(duplicates, "masks", masks_folder_raw, masks_folder_preprocessed)

        # create corresponding metadata DataFrame without any duplicates. the .PNG extension has to be specially treated otherwise nothing is found in meta file
        #cleaned_metadata_df = metadata_df[metadata_df[meta_column_name].isin(non_duplicate_files)]
        cleaned_metadata_df = metadata_df[metadata_df[meta_column_name].str.strip().str.lower().isin([f.split('.')[0].lower() for f in non_duplicate_files])]
        print(f"{'>'*10} Copying corresponding Metafile: {new_metadata_file} ")
        cleaned_metadata_df.to_excel(new_metadata_file, index=False)                                                        #>> save the cleaned DataFrame to a new Excel file

        end_time2 = time.time()
        print(f"{' '*20} copying all non duplicates for {category} took: {(end_time2 - start_time2):.4f} seconds.")
else:
    print(f"\n ❌ duplicates check and data copying is switched off, set 'copy_data1=True' if needed")   
   
# 4. check resolution, resize pics if neccessary and copy directly to a new sub folder of processed data
if resize_resolution:
    correct_res= []                                                                                                 #>> flag list whether the resolution is equal or not
    for mm, category in enumerate(pic_categories):
        start_time7 = time.time()
        print(f"\n{'>'*10} starting the resolution check and resizing of masks and xrays for: {category}        Go! and fetch a coffee!")
        xray_folder_preprocessed = os.path.join(base_path_preprocessed, category, pic_subf_xrays)                   #>> construct the paths
        masks_folder_preprocessed = os.path.join(base_path_preprocessed, category, pic_subf_masks)
        xray_folder_resized = os.path.join(base_path_resized, category, pic_subf_xrays)                             #>> construct the paths to resized pics
        masks_folder_resized = os.path.join(base_path_resized, category, pic_subf_masks)
        old_metadata_file= os.path.join(base_path_preprocessed, metadata_files[mm].split('.')[0] + '_preproc.xlsx')    #>> path + filename for cleaned Metadata file
        new_metadata_file= os.path.join(base_path_resized, metadata_files[mm].split('.')[0] + '_resized.xlsx')      #>> path + filename for cleaned Metadata file

        shutil.copyfile(old_metadata_file, new_metadata_file)                                                       #>> copy the metadata file as is to the resized folder

        resol_xrays= check_resolution(xray_folder_preprocessed)                                                     #>> check the resolution of the xrays
        resol_masks= check_resolution(masks_folder_preprocessed)                                                    #>> check the resolution of the masks
        
        if resol_xrays == resol_masks:                                                                             #>> if resolution is same just copy all files as they are
            correct_res.append(True)
            print(f"\n ✅ resolution of masks and xrays of data set: {category} are EQUAL")
            shutil.copytree(xray_folder_preprocessed, xray_folder_resized, dirs_exist_ok=True)
            shutil.copytree(masks_folder_preprocessed, masks_folder_resized, dirs_exist_ok=True)
            print("✅ Copied files WITHOUT resizing to the 'resized' folders")           
        elif resol_xrays is not None and resol_masks is not None:                                                   #>> Downsize the higher resolution to match the lower one
            target_resolution = min(resol_xrays, resol_masks)
            print(f" ❌ The resolution of xrays and masks for {category} differ! X-rays: {resol_xrays} Masks: {resol_masks} ")                          
            print(f"\n--- start resizing xrays and masks of category: '{category}' to a uniform resolution of {target_resolution}")
            resize_images(xray_folder_preprocessed, xray_folder_resized, target_resolution)                         #>> call the downsize function
            resize_images(masks_folder_preprocessed, masks_folder_resized, target_resolution)
            correct_res.append(True)
        else:                                                                                                       #>> if something went wrong
            print(f"\n ❌ Skipping resizing for {category} due to inconsistent resolutions.")

        end_time7 = time.time()
        print(f"{' '*20} resizing of all pictures of {category} took: {(end_time7 - start_time7):.4f} seconds.")   
else:
    print(f"\n ❌ Image resolution check and harmonization is switched off, set 'resize_resolution=True' if needed") 

# 5. normalize (scale the pixel values from 0 to 1) for better model training
if normalize_pics:                                                                                                  #>> if normalization is wanted
    for mm, category in enumerate(pic_categories):
        start_time8 = time.time()
        print(f"\n{'>'*10} starting the normalization of the xrays for category: '{category}' Go! and fetch a coffee!")
        xray_folder_resized = os.path.join(base_path_resized, category, pic_subf_xrays)                             #>> construct the paths
        masks_folder_resized = os.path.join(base_path_resized, category, pic_subf_masks)
        xray_folder_normalized = os.path.join(base_path_normalized, category, pic_subf_xrays)                       #>> construct the paths to normalized pics
        masks_folder_normalized = os.path.join(base_path_normalized, category, pic_subf_masks)        
        old_metadata_file= os.path.join(base_path_resized, metadata_files[mm].split('.')[0] + '_resized.xlsx')      #>> path + filename for cleaned Metadata file
        new_metadata_file= os.path.join(base_path_normalized, metadata_files[mm].split('.')[0] + '_normalized.xlsx')      #>> path + filename for cleaned Metadata file   
        
        normalize_images(xray_folder_resized, xray_folder_normalized)                                               #>> normalize the xrays to numpy arrays
        normalize_images(masks_folder_resized, masks_folder_normalized)                                             #>> normalize the masks to numpy arrays
       
        # shutil.copytree(xray_folder_resized, xray_folder_normalized, dirs_exist_ok=True)                            #>> copy the real xrays as well in the new folder
        # shutil.copytree(masks_folder_resized, masks_folder_normalized, dirs_exist_ok=True)                          #>> copy the real masks files as well in the new folder
        shutil.copyfile(old_metadata_file, new_metadata_file)                                                       #>> copy the metadata file as is to the resized folder      
        print(f" ✅ Copied files to the 'normalized' folders. BE AWARE that all normalized pictures are numpy arrays now!")

        end_time8= time.time()
        print(f"{' '*20} the normalization for {category} took: {(end_time8 - start_time8):.4f} seconds.")
else:
    print(f"\n ❌ normalization is switched off, set 'normalize_pics=True' if needed")

    
# 6. Data Augmentation: Creating new versions of images by applying transformations like rotations or flips to enable a better model training
if augment_pics:
    start_time9 = time.time()
#    under construction
    end_time9= time.time()
    print(f"the augmentation of the images for {category} took: {(end_time9 - start_time9):.4f} seconds.")
else:
    print(f"\n ❌ augmentation is switched off, set 'augment_pics=True' if needed") 



end_time = time.time()
print(f"\n The whole program took {(end_time - start_time):.4f} seconds.")


"""
Things that are not implemented yet:
Normalization: Adjusting pixel values to a standard range (e.g., 0 to 1) to help the model learn more efficiently.

Data Augmentation: Creating new versions of your images by applying transformations like rotations or flips to make your model more robust.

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