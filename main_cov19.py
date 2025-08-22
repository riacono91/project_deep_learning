"""
# project: cov-19
# project mentor: 
# project team: Rita, Nizar, Stephen
# project kick off: 2025-08-11
# verion: 2025-08-22 
# Type: Main
# Task: this is the main program for the covid-19 xray detection project
# It is split in a cascade of task sections for the different steps. The section numbers are:
# 0:    online download of raw data
# 1-5:  several data check&preparation steps
# 6:    split the data and create separate folders with training, test etc. data
# 7:    data augmentation
# tbd.: Create a Dataset
# tbd.: data split
# tbd.: model training
# tbd.: analysis&interpretation
# Each of the sections can be switched ON or OFF in the "select_section" according to the needs
#
# variables section: -------------------------------------------------------------------------------------------------------
#
#
# remark section: ----------------------------------------------------------------------------------------------------------
#
#
# copywrite section: -------------------------------------------------------------------------------------------------------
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
from src.data_check.data_precheck1 import check_coherence
from src.data_check.data_precheck1 import check_pixels_blackwhite
from src.data_check.data_precheck1 import check_duplicates
from src.data_check.data_precheck1 import print_duplicates
from src.data_check.data_precheck1 import copy_non_duplicates
from src.data_check.online_data_download import online_data_download
from src.data_check.manipulate_pics import check_resolution
from src.data_check.manipulate_pics import resize_images
from src.data_check.manipulate_pics import normalize_images
from src.data_check.manipulate_pics import split_data
from src.data_check.manipulate_pics import augment_images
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
base_path_preprocessed = r"./data/processed/1PreProc"                           #>> path node to the PREprocessed data 
base_path_resized = r"./data/processed/2resized"                                #>> path node to the resized picture data 
base_path_normalized= r"./data/processed/3normalized"                           #>> path node to the normalized picture data 
base_path_split= r"./data/processed/4split"                                     #>> path node to the splitted picture data 
base_path_augmented= r"./data/processed/5augmented"                             #>> path node to the created augmented picture data

# select_section: select the modules of data preprocessing that shall be executed ---------------------------------------------------------
reload_data= False                                                               #>> switches the data reload from kaggle on=True or off=False
do_data_precheck= True                                                          #>> switches the data pre check on=True or off=False
check_duplicates1= False                                                         #>> switches the duplicates check on=True or off
resize_resolution= False                                                         #>> switches the picture resolution resize function on=True or off
normalize_pics= False                                                            #>> switches the xray normalization function on=True or off
split_pics= False                                                                #>> switches the data split function on=True or off
augment_pics= False                                                              #>> switches the augmentation of the images on=True or off

# define base variables
# Dictionary to track the success of each step
success = {0: False, 1: False, 2: False, 3: False,                              #>> Dictionary to track the success(True) of each section
        4: False, 5: False, 6: False, 7: False, 8: False}
split_factor = {'train': 0.8, 'validation': 0.1, 'test': 0.1}                   #>> dictionary for the split factor 80% training, 10% validation, 10% testing

# if __name__ == "__main__":

# section 0: in case fresh download of kaggle cov-19 data is neccessary, download the latest data set directly from kaagle
if reload_data:
    success[0]= False
    start_time3 = time.time()
    success[0]= online_data_download(base_path_download, dataset_name)
    if not success[0]:
        print(" ❌ Download of new raw data failed. Exiting the program.")
        exit()
    else:
        print(" ✅ the Download of new raw data files was successful")
    end_time3 = time.time()
    print(f"{' '*20} the download of the new raw data took: {(end_time3 - start_time3):.4f} seconds.")
else:
    print(f"\n ❌ Online download of raw data is switched off, set 'reload_data= True' if needed")
    
# From here starts the real program ---------------------------------------------------------------------------------------------------------
#if __name__ == "__main__":
start_time = time.time()

# section 1: Organize Data: Structure your folders to clearly categorize sick and non-sick patients AND build the segmentation masks for all immages
# Theese are binary (black&white) images that highlight the exact area of interest, >> this is already in the kaagle data

# section 2: check basic parameters for each given picture category ---------------------------------------------------------------------------------
if do_data_precheck:                                                                                                #>> if data precheck is wanted
    correct_res= []                                                                                                 #>> flag list whether the resolution is equal or not                                                                                             
    for mm, category in enumerate(pic_categories):
        success[2]= False
        start_time5 = time.time() 
        print(f"\n{'='*50} Beginning pre checks for category: {category} ")
        xray_folder_raw = os.path.join(base_path_raw_data, category, pic_subf_xrays)                                #>> build the paths to the data
        masks_folder_raw = os.path.join(base_path_raw_data, category, pic_subf_masks)
        metadata_file= os.path.join(base_path_raw_data, metadata_files[mm])
        try:
            metadata_df = pd.read_excel(metadata_file)                                                              #>> load corresponding metadata file
        except FileNotFoundError:
            print(f"❌ Error: The metadata file '{metadata_file}' was not found. Please update the path in the script")
            exit()   
        
        check_coherence(xray_folder_raw, masks_folder_raw, metadata_df)                                             #>> Check 1: Coherence
        check_pixels_blackwhite(masks_folder_raw)                                                                         #>> Check 2: that all masks pictures contain black and white only
        end_time5 = time.time()
        print(f"{' '*20} the pre check for {category} took: {(end_time5 - start_time5):.4f} seconds.")
else:
    print(f"\n ❌ data precheck is switched off, set 'do_data_precheck= True' if needed") 

# section 3: check for duplicates AND copy the preprocessed data to the choosen folder node --------------------------------------------------------
if check_duplicates1:
    for mm, category in enumerate(pic_categories):
        success[3]= False
        start_time2 = time.time()
        print(f"\n{'>'*50} searching for duplicates in the raw data of: {category}")
        xray_folder_raw = os.path.join(base_path_raw_data, category, pic_subf_xrays)
        masks_folder_raw = os.path.join(base_path_raw_data, category, pic_subf_masks)
        metadata_file= os.path.join(base_path_raw_data, metadata_files[mm])
        try:
            metadata_df = pd.read_excel(metadata_file)                                                                      #>> load corresponding metadata file
        except FileNotFoundError:
            print(f"❌ Error: The metadata file '{metadata_file}' was not found "
                "Please update the path in the script.")
            exit()
        start_time6 = time.time()
        duplicates= check_duplicates(masks_folder_raw)                                                                      #>> check for duplicates and store them
        end_time6 = time.time()
        print(f"the check for duplicates for {category} took: {(end_time6 - start_time6):.4f} seconds\n")

        # Define and create the paths to the PRE-PROCESSED data ------------------------------------------------------------------------------------
        xray_folder_preprocessed = os.path.join(base_path_preprocessed, category, pic_subf_xrays)
        masks_folder_preprocessed = os.path.join(base_path_preprocessed, category, pic_subf_masks)
        new_metadata_file= os.path.join(base_path_preprocessed, metadata_files[mm].split('.')[0] + '_preproc.xlsx')    #>> path + filename for cleaned Metadata file
        
        # copy all xray data from the raw folder to the preprocessed folder  WITHOUT any duplicates ------------------------------------------------
        success[3], non_duplicate_files= copy_non_duplicates(duplicates, "xrays", xray_folder_raw, xray_folder_preprocessed)
               
        # copy all xray data from the raw folder to the preprocessed folder  WITHOUT any duplicates ------------------------------------------------
        success[3], non_duplicate_files= copy_non_duplicates(duplicates, "masks", masks_folder_raw, masks_folder_preprocessed)

        # create corresponding metadata DataFrame without any duplicates. the .PNG extension has to be specially treated otherwise nothing is found in meta file
        #cleaned_metadata_df = metadata_df[metadata_df[meta_column_name].isin(non_duplicate_files)]
        cleaned_metadata_df = metadata_df[metadata_df[meta_column_name].str.strip().str.lower().isin([f.split('.')[0].lower() for f in non_duplicate_files])]
        print(f"{'>'*10} Copying corresponding Metafile: {new_metadata_file} ")
        cleaned_metadata_df.to_excel(new_metadata_file, index=False)                                                        #>> save the cleaned DataFrame to a new Excel file

        end_time2 = time.time()
        print(f"{' '*20} copying all non duplicates for {category} took: {(end_time2 - start_time2):.4f} seconds.")
else:
    print(f"\n ❌ duplicates check and data copying is switched off, set 'check_duplicates1= True' if needed")   
   
# section 4: check resolution, resize pics if neccessary and copy directly to a new sub folder of processed data
if resize_resolution:
    correct_res= []                                                                                                 #>> flag list whether the resolution is equal or not
    for mm, category in enumerate(pic_categories):
        success[4]= False
        start_time7 = time.time()
        print(f"\n{'>'*10} starting the resolution check and resizing of masks and xrays for: {category}        Go! and fetch a coffee!")
        xray_folder_preprocessed = os.path.join(base_path_preprocessed, category, pic_subf_xrays)                   #>> construct the paths
        masks_folder_preprocessed = os.path.join(base_path_preprocessed, category, pic_subf_masks)
        xray_folder_resized = os.path.join(base_path_resized, category, pic_subf_xrays)                             #>> construct the paths to resized pics
        masks_folder_resized = os.path.join(base_path_resized, category, pic_subf_masks)
        old_metadata_file= os.path.join(base_path_preprocessed, metadata_files[mm].split('.')[0] + '_preproc.xlsx')    #>> path + filename for cleaned Metadata file
        new_metadata_file= os.path.join(base_path_resized, metadata_files[mm].split('.')[0] + '_resized.xlsx')      #>> path + filename for cleaned Metadata file

        resol_xrays= check_resolution(xray_folder_preprocessed)                                                     #>> check the resolution of the xrays
        resol_masks= check_resolution(masks_folder_preprocessed)                                                    #>> check the resolution of the masks

        os.makedirs(base_path_resized, exist_ok=True)                                                               #>> create the new folder node
        shutil.copyfile(old_metadata_file, new_metadata_file)                                                       #>> copy the metadata file as is to the resized folder
        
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
    print(f"\n ❌ Image resolution check and harmonization is switched off, set 'resize_resolution= True' if needed") 

# section 5: normalize (scale the pixel values from 0 to 1) for better model training
if normalize_pics:                                                                                                  #>> if normalization is wanted
    for mm, category in enumerate(pic_categories):
        success[5]= False
        start_time8 = time.time()
        print(f"\n{'>'*10} starting the normalization of the images for category: '{category}' Go! and fetch a coffee!")
        xray_folder_resized = os.path.join(base_path_resized, category, pic_subf_xrays)                             #>> construct the paths
        masks_folder_resized = os.path.join(base_path_resized, category, pic_subf_masks)
        xray_folder_normalized = os.path.join(base_path_normalized, category, pic_subf_xrays)                       #>> construct the paths to normalized pics
        masks_folder_normalized = os.path.join(base_path_normalized, category, pic_subf_masks)        
        old_metadata_file= os.path.join(base_path_resized, metadata_files[mm].split('.')[0] + '_resized.xlsx')      #>> path + filename for cleaned Metadata file
        new_metadata_file= os.path.join(base_path_normalized, metadata_files[mm].split('.')[0] + '_normalized.xlsx')      #>> path + filename for cleaned Metadata file   
        
        normalize_images(xray_folder_resized, xray_folder_normalized)                                               #>> normalize the xrays to numpy arrays
        normalize_images(masks_folder_resized, masks_folder_normalized)                                             #>> normalize the masks to numpy arrays
       
        # shutil.copytree(xray_folder_resized, xray_folder_normalized, dirs_exist_ok=True)                          #>> copy the real xrays as well in the new folder
        # shutil.copytree(masks_folder_resized, masks_folder_normalized, dirs_exist_ok=True)                        #>> copy the real masks files as well in the new folder
        os.makedirs(masks_folder_normalized, exist_ok=True)                                                         #>> create the new folder node
        shutil.copyfile(old_metadata_file, new_metadata_file)                                                       #>> copy the metadata file as is to the resized folder      
        print(f" ✅ Copied files to the 'normalized' folders. BE AWARE that all normalized pictures are numpy arrays now!")

        end_time8= time.time()
        print(f"{' '*20} the normalization for {category} took: {(end_time8 - start_time8):.4f} seconds.")
else:
    print(f"\n ❌ normalization is switched off, set 'normalize_pics=True' if needed")


# section 6: Data splitting in train, test etc. data ------------------------------------------------------------------------------------------------------
if split_pics:                                                                                                      #>> if data set splitting is wanted
    for mm, category in enumerate(pic_categories):
        success[6]= False
        start_time9 = time.time()
        print(f"\n{'>'*10} starting the data set splitting for category: '{category}' Go! and fetch a coffee!")
        xray_folder_normalized = os.path.join(base_path_normalized, category, pic_subf_xrays)                       #>> construct the paths to normalized pics
        masks_folder_normalized = os.path.join(base_path_normalized, category, pic_subf_masks)       
        xray_folder_split = os.path.join(base_path_split, category, pic_subf_xrays)                                 #>> define the path to the splitted data set        
        masks_folder_split = os.path.join(base_path_split, category, pic_subf_masks)
        
        xray_success = split_data(xray_folder_normalized, xray_folder_split, split_factor)                          #>> Split X-ray images
        masks_success = split_data(masks_folder_normalized, masks_folder_split, split_factor)                       #>> Split masks images
        
        success[6] = xray_success and masks_success                                                                 #>> success only when both splits are ok      
        end_time9= time.time()
        print(f"the data split for {category} took: {(end_time9 - start_time9):.4f} seconds.")
else:
    print(f"\n ❌ data split is switched off, set 'split_pics= True' if needed") 

    
# section 7: Data Augmentation: Creating new versions of images by applying transformations like ----------------------------------------------------------
#               rotations or flips to enable a better model training
if augment_pics:
    success[7]= False
    start_time10 = time.time()
#    under construction
    #success[7]= augment_images(input_folder, output_folder, how1)
    end_time10= time.time()
    print(f"the augmentation of the images for {category} took: {(end_time10 - start_time10):.4f} seconds.")
else:
    print(f"\n ❌ augmentation is switched off, set 'augment_pics= True' if needed") 



end_time = time.time()
print(f"\n The whole program took {(end_time - start_time):.4f} seconds.")


"""
Things that are not implemented yet:
Split Data: Divide your dataset into three parts: a training set (for model training), a validation set (for tuning hyperparameters), 
and a test set (for final evaluation)

Data Augmentation: Creating new versions of your images by applying transformations like rotations or flips to make your model more robust.

Create a Dataset: Use a library like tensorflow or pytorch to create a dataset that pairs each resized X-ray image 
with its corresponding resized mask and a label (sick/non-sick)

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