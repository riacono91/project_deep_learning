"""
# project: cov-19
# project mentor: 
# project team: Rita, Nizar, Stephen
# project kick off: 2025-08-11
# verion: 2025-09-04
# Type: Main
# Task: this is the main program for the covid-19 xray detection project
# It is split in a cascade of task sections for the different steps. The section numbers are:
# 0:    online download of raw data
# 1:    create the masks file for each image  >> not neccessary already delivered
# 2-4:  several data check&preparation steps
# 5:    crop all of the remaining images with their respective masks
# 6:    normalize the remaining xrays
# 7:    split the data and create separate folders with training, test etc. data
# 8:    data augmentation
# ---------------------------------------------------------end of data preparation
# tbd.: Create a Dataset
# tbd.: model training
# tbd.: analysis&interpretation
# 
#
# variables section: -------------------------------------------------------------------------------------------------------
#
#
# remark section: ----------------------------------------------------------------------------------------------------------
# Each of the sections can be switched ON or OFF in the "select_section" according to the needs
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
#import matplotlib.pyplot as plt
import time                                                                     #>> lib enables a lot of time and timing functions
import os                                                                       #>> lib to interact with the OP-system, creating directories, listing files etc
import shutil                                                                   #>> lib for higher-level file operations, copying and deleting entire directories etc
# import textwrap                                                               #>> lib 
from pathlib import Path


# import all neccessary project functions
from src.data_check.data_precheck1 import check_coherence
from src.data_check.data_precheck1 import check_pixels_blackwhite
from src.data_check.data_precheck1 import check_duplicates
from src.data_check.data_precheck1 import check_duplicates2
from src.data_check.data_precheck1 import print_duplicates
from src.data_check.data_precheck1 import copy_non_duplicates
from src.data_check.data_precheck1 import check_outliers
from src.data_check.online_data_download import online_data_download
from src.data_check.online_data_download import recombine_covid_qu_ex
from src.data_check.online_data_download import reduce_filenumber
from src.data_check.online_data_download import integrate_covid_qu_ex
from src.data_check.online_data_download import change_categories
from src.data_check.manipulate_pics import check_resolution
from src.data_check.manipulate_pics import resize_images
from src.data_check.manipulate_pics import maskcrop_images
from src.data_check.manipulate_pics import normalize_images
from src.data_check.manipulate_pics import split_data
from src.data_check.manipulate_pics import histogram_match
from src.data_check.manipulate_pics import plot_histograms
from src.data_check.manipulate_pics import augment_images
from src.data_check.manipulate_pics import save_images_to_npy
#from src.data_check.data_precheck1 import delete_duplicates


# define the pathes to the raw and processed data -------------------------------------------------------------------------
dataset_names = {0: r"tawsifurrahman/covid19-radiography-database"                      #>> define all URLs where to get raw data from, as many as you like and have time
                 ,1: r"anasmohammedtahir/covidqu"}
fnames_downloaded= {0: "raw0", 1: "raw1"}                                               #>> path nodes for the downloaded data sets
main_dataset_name= 'COVID-19_Radiography_Dataset'                                       #>> subfolder name of main data set
second_dataset_name= 'Lung Segmentation Data/Lung Segmentation Data'                    #>> original subfolder name of covid-qu-ex data set that we want to integrate
cleaned_second_dataset_name= 'Lung Segmentation Data'                                   #>> cleaned subfolder name where covid-qu-ex data set shall be copied to
combined_dataset_name= 'both_data_sets'                                                 #>> subfolder name of the combined dataset of MAIN AND covid-qu-ex


root_path= r"./data"                                                                    #>> path root node for the data sets
base_path_raw_data = os.path.join(root_path, 'raw', combined_dataset_name )             #>> path node to the final WORKING RAW data set                   
base_path_download= os.path.join(root_path, "download")                                 #>> path node for the downloaded original zip data, r for raw format
base_path_combined= os.path.join(base_path_download, 'raw_combined')                    #>> path node for the folder tree with both data sets combined to one
base_path_reduced= os.path.join(base_path_download, 'raw_reduced')                      #>> path node for the folder tree with the filenumber reduced data set

main_metadata_files = ["COVID.metadata.xlsx", "Lung_Opacity.metadata.xlsx", "Normal.metadata.xlsx", "Viral Pneumonia.metadata.xlsx"]
meta_column_name= "FILE NAME"                                                           #>> exact name of the column in metadata files where the pic name is stored
new_metadata_files = ["COVID.metadata.xlsx", "Non-COVID.metadata.xlsx", "Normal.metadata.xlsx"]

base_path_without_duplicates = os.path.join(root_path, "processed/1No_duplicates")      #>> path node to the PREprocessed data
base_path_without_outliers = os.path.join(root_path, "processed/2No_outliers")          #>> path node to the PREprocessed data
base_path_resized = os.path.join(root_path, "processed/3resized")                       #>> path node to the resized picture data
base_path_cropped = os.path.join(root_path, "processed/4maskcropped")                   #>> path node to the resized picture data
base_path_normalized= os.path.join(root_path, "processed/5normalized")                  #>> path node to the normalized picture data 
base_path_split= os.path.join(root_path, "processed/6split")                            #>> path node to the splitted picture data 
base_path_histogram= os.path.join(root_path, "processed/7histogram")                    #>> path node to the brightness adjusted picture data
base_path_augmented= os.path.join(root_path, "processed/8augmented")                    #>> path node to the created augmented picture data
base_path_csvs= os.path.join(root_path, "processed/9npys")                              #>> path node to the created augmented picture data
#    extensions for file names and folder names -------------------------------------------------------------------------------------
ext_unsplitted= '_unsplitted'                                                           #>> extension for the folder tree with the unsplitted SECOND dataset
ext_recategorized= '_categorized'                                                       #>> extension for the folder tree with the recategorized MAIN dataset
sub1= { 0: 'Train', 1: 'Test', 2: 'Val'}                                                #>> dictionary with the names of the subfolder names for data split
sub2= { 0: 'COVID', 1: 'Lung_Opacity', 2: 'Normal', 3: 'Viral Pneumonia'}               #>> dictionary with the names of the ORIGINAL categories of data of the MAIN data set
sub3= { 0: 'images', 1: 'masks'}                                                        #>> dictionary with the ORIGINAL folder names of the images and masks of the MAIN data set
new_sub2= { 0: 'COVID', 1: 'Non-COVID', 2: 'Normal'}                                    #>> dictionary with the names of the changed categories of the MAIN data set
new_sub3= { 0: 'images', 1: 'masks'}                                                    #>> dictionary with the names of the categories of the images and masks folder of the MAIN data set
help_sub1= { 0: 'Train', 1: 'Test', 2: 'Val'}                                           #>> dictionary with the names of the first ORIGINAL subfolder level of COVID-QU-Ex
help_sub2= { 0: 'COVID-19', 1: 'Non-COVID', 2: 'Normal'}                                #>> dictionary with the names of the ORIGINAL categories of COVID-QU-Ex
help_sub3= { 0: 'images', 1: 'lung masks'}                                              #>> dictionary with the names of the ORIGINAL second subfolder levels of COVID-QU-Ex  
#
# ######################################  switch section ##########################################################################################################
# ------------------------- here is the switch to download both data sets from Internet
download_data= False                                                                    #>> switches the data reload from kaggle on=True or off=False
# ------------------------- here are the switches to create the RAW data set, ALL 3 steps must be performed to create a valid RAW data set !!!
unsplit_data= False                                                                     #>> switches the recombination of the splitted second data set: COVID-QU-Ex on=True or off=False
recategorize_data= False                                                                #>> switches the combine and rearrangement of the categories of the MAIN data set on=True or off=False                   
combine_sets= False                                                                     #>> switches the integration of the COVID-QU-Ex data into MAIN set on=True or off=False
# ------------------------- here is the switch to create an extra smaller raw_combined_reduced data set from the maximum RAW data set
reduce_data= False                                                                      #>> switches the reducing of the number of files of the data sets on=True or off=False
#-------------------------- here start the switches for the real RAW data preprocessing
do_data_precheck= False                                                                 #>> switches the data pre check on=True or off=False
check_duplicates1= False                                                                #>> switches the duplicates check on=True or off
check_outliers1= False                                                                  #>> switches the outliers check on=True or off
move_outliers= False                                                                    #>> move all found outliers in subfolders outliers=True or not in each category
resize_resolution= False                                                                #>> switches the picture resolution resize function on=True or off
crop_masks= False                                                                       #>> switches crop images with their masks function on=True or off
normalize_pics= False                                                                   #>> switches the xray normalization function on=True or off
split_pics= False                                                                       #>> switches the data split function on=True or off
histogram_adjust= False                                                                 #>> switches the brightness balancing of the images on=True or off
augment_pics= False                                                                     #>> switches the augmentation of the images on=True or off
save_npy= True                                                                         #>> switches the saving of the images into .csv on=True or off
# ################################################################################################################################################################

# define base variables
brightness_threshold= (61, 202)                                                         #>> define thresholds for brightness and contrast checks, Values come from Ritas analysis               
contrast_threshold=(26/255, 91/255) 
success = {0: False, 1: False, 2: False, 3: False, 4: False,                            #>> Dictionary to track the success(True) of each section
           5: False, 6: False, 7: False, 8: False, 9: False,
           10: False, 11: False, 12: False, 13: False }
split_factor = {sub1[0]: 0.8, sub1[2]: 0.1, sub1[1]: 0.1}                               #>> dictionary for the split factor 80% training, 10% validation, 10% testing
start_time= np.zeros(100)                                                               #>> create vector to store the starttimes of all sections
end_time= np.zeros(100)                                                                 #>> create vector to store the endtimes of all sections

# From here the real program starts -----------------------------------------------------------------------------------------------------------------
# if __name__ == "__main__":
start_time[99] = time.time()

# section 0: in case fresh download of kaggle cov-19 data is neccessary, download the latest data set directly from kaagle
if download_data:
    success_downloads= np.zeros(len(dataset_names)) 
    success[0]= False
    data_set_paths= []
    start_time[0] = time.time()
    for ii, url_target in enumerate(dataset_names.items()):
        data_set_paths.append(os.path.join(base_path_download, fnames_downloaded[ii] ) )                                    #>> create target path for respective raw data set
        print("data_set_paths: ", data_set_paths)
        success_downloads[ii]= online_data_download(data_set_paths[ii], url_target[1])
        if not success_downloads[ii]:
            print(f" ❌ Direct download of new raw data from URL: {dataset_names[ii]} failed. Exiting the program.")
            exit()
        else:
            print(f"\n ✅ Success downloading new raw data files from: {dataset_names[ii]} ")    
        
    if (success_downloads.all()== True):                                                                                    #>> final test whether all steps in this section have been successful
        print(f"\n ✅ {'='*46} all {ii} data sets have been successful downloaded")
        success[0]= True
    else:
        print(f" ❌ Error: something went wrong with online data set downloads, please check!")
    
    end_time[0] = time.time()
    print(f"{' '*20} the download of the new raw datas took: {(end_time[0] - start_time[0]):.4f} seconds.")
else:
    print(f"\n ❌ Online download of raw data is switched off, set 'download_data= True' if needed")


# section 0-1: take the online downloaded COVID-QU-Ex data and RECOMBINE all it splitted subfolder Train, Val, Test
if unsplit_data:                                                                                                          #>> when the recombination of the COVID-QU-Ex is wanted
    success_recombine= False
    data_set_paths= []
    dataset_num= 1                                                                                                          #>> select which of the datasets has to be processed
    covid_qu_ex_path= (os.path.join(base_path_download, fnames_downloaded[dataset_num]))                                    #>> create origin path where to find the raw data of COVID-QU-Ex
    recombined_path= os.path.join(covid_qu_ex_path + ext_unsplitted)                                                         #>> create main folder path under the download folder to store the recombined data set
    start_time[55] = time.time()
        
    print(f"\n ✅ {'='*46} start unsplitting the splitted COVID-QU-Ex data set: {dataset_names[dataset_num]}")
    sub_path_origin= second_dataset_name                                                                                    #>> define the subpaths for data set
    success_recombine= recombine_covid_qu_ex(covid_qu_ex_path, recombined_path, help_sub1, help_sub2, help_sub3, sub_path_origin, cleaned_second_dataset_name)
    if not success_recombine:                                                                                               #>> check success of recombination
        print(f" ❌ unsplitting of the data set: {covid_qu_ex_path} failed! Do in manually please")
        success[1]= False        
    else:
        print(f"\n ✅ Success unsplitting data set: {covid_qu_ex_path}")            
        success[1]= True    
    
    end_time[55] = time.time()
    print(f"{' '*20} unsplitting of the COVID-QU-Ex data set took: {(end_time[55] - start_time[55]):.4f} seconds.")
else:
    print(f"\n ❌ unsplitting of the COVID-QU-Ex data set is switched off, set 'unsplit_data= True' if needed")


# section 0-2: take the MAIN data set and combine the 2 categories LungOpacity and Viral Pneumonia into Non-COVID
if recategorize_data:                                                                                                       #>> when the recombination of the COVID-QU-Ex is wanted
    success_recategorize= False
    data_set_paths= [] 
    dataset_num= 0 
    raw0_path= (os.path.join(base_path_download, fnames_downloaded[0], main_dataset_name))                                  #>> create origin path where to find the raw data of COVID-QU-Ex
    categorized_path= os.path.join(base_path_download, fnames_downloaded[0]+ ext_recategorized, main_dataset_name)          #>> create main folder path under the download folder to store the recombined data set
    start_time[56] = time.time()
            
    cross_reference_sub2= {'COVID': 'COVID', 'Viral Pneumonia': 'Non-COVID', 'Normal': 'Normal', 'Lung_Opacity': 'Non-COVID'}      #>> define the cross references which category of original goes to which of new data set
    cross_reference_sub3= {'images': 'images', 'masks': 'masks'}                                                            #>> define the cross references which sub category of COVID-QU-Ex goes to which of MAIN
    print(f"\n {'='*46} start rearranging the categories of data set: {dataset_names[dataset_num]}")

    success_recategorize= change_categories(raw0_path, categorized_path, sub2, sub3, cross_reference_sub2, cross_reference_sub3)
    if not success_recategorize:                                                                                            #>> check success of recombination
        print(f" ❌ rearranging of the categories for data set: {main_dataset_name} failed!")
        success[2]= False        
    else:
        print(f"\n ✅ Success rearranging of the categories of the data set: {main_dataset_name}")            
        success[2]= True    
    end_time[56] = time.time()
    print(f"{' '*20} rearranging the categories of the MAIN data set took: {(end_time[56] - start_time[56]):.4f} seconds.")
else:
    print(f"\n ❌ rearranging the categories of the MAIN data is switched off, set 'recategorize_data= True' if needed")


# section 0-3: take the RECOMBINED COVID-QU-Ex data set and INTEGRATE as "howmany" random files of EACH category into the MAIN data set
if combine_sets:                                                                                                           #>> when the recombination of the COVID-QU-Ex is wanted
    start_time[57] = time.time()
    success_integrate= False
    howmany:int= 0                                                                                                          #>> number of files from each subfolder of COVID-QU-Ex, that shall be integrated, 0 means ALL !
    main_dataset_path= os.path.join(base_path_download, fnames_downloaded[0]+ ext_recategorized, main_dataset_name)         #>> create origin path where to find the downloaded MAIN raw data set
    covid_qu_ex_path= (os.path.join(base_path_download, fnames_downloaded[1] + ext_unsplitted, cleaned_second_dataset_name))    #>> create origin path where to find the combined data of COVID-QU-Ex
    total_dataset_path= (os.path.join(base_path_combined, combined_dataset_name))                                           #>> create origin path of the MAIN data WITH integrated COVID-QU-Ex data
    cross_reference_sub2= {'COVID-19': 'COVID', 'Non-COVID': 'Non-COVID', 'Normal': 'Normal'}                               #>> define the cross references which category of COVID-QU-Ex goes to which of MAIN
    cross_reference_sub3= {'images': 'images', 'lung masks': 'masks'}                                                       #>> define the cross references which sub category of COVID-QU-Ex goes to which of MAIN
    
    #print(f"main_dataset_path: {main_dataset_path}    covid_qu_ex_path: {covid_qu_ex_path}  ")
    #print(f"total_dataset_path: {total_dataset_path}     ")
    print(f"\n ✅ {'='*46} start integrating the unsplitted data set:   {dataset_names[1]}")
    
    success_integrate= integrate_covid_qu_ex(main_dataset_path, covid_qu_ex_path, total_dataset_path, howmany,              #>> call the function with all the folder structure info
                                             meta_column_name, help_sub2, help_sub3,
                                             cross_reference_sub2, cross_reference_sub3)    
    if not success_integrate:                                                                                               #>> check success
        print(f" ❌ integration of the unsplitted data set: {covid_qu_ex_path} into: {main_dataset_name} failed!")
        success[3]= False        
    else:
        print(f"\n ✅ Success integrating data set: {covid_qu_ex_path} into: {main_dataset_name}")            
        success[3]= True    
    
    end_time[57] = time.time()
    print(f"{' '*20} combining of the COVID-QU-Ex data set took: {(end_time[57] - start_time[57]):.4f} seconds.")
else:
    print(f"\n ❌ combining of the data sets is switched off, set 'combine_sets= True' if needed")


# section 0-4: take the large combined raw data set and copy RANDOMLY only as many files from EACH subfolder as defined in "howmany" 
#               to an new smaller data set folder. > this is for development purposes ONLY
if reduce_data:                                                                                                             #>> when the integration of the COVID-QU-Ex is wanted
    howmany:int= 100                                                                                                        #>> number of files from each subfolder, that shall be integrated, 0 means ALL !
    success_reduce= False
    success[4]= False
    data_set_path= os.path.join(base_path_combined, combined_dataset_name)                                                  #>> create source path for main raw data set
    target_path= os.path.join(base_path_reduced, combined_dataset_name)                                                     #>> create target path for reduced main raw data set
    start_time[58] = time.time()
    print(f"data_set_path: {data_set_path}    target_path: {target_path}  ")
    
    print(f"\n{'='*46} start file reduction of data set: {data_set_path}  FOR DEVELOPMENT ONLY! ")
    
    success_reduce= reduce_filenumber(data_set_path, target_path, howmany, new_sub2, new_sub3,                              #>> keep ONLY the first "howmany" files of EACH subfolder
                                      new_metadata_files, meta_column_name)   
    if not success_reduce:
        print(f" ❌ data reduction of data set: {data_set_path} failed! Do in manually please")
        success[4]= True        
    else:
        print(f"\n ✅ data reduction of data set successful: {data_set_path}")            
        success[4]= True    
    
    end_time[58] = time.time()
    print(f"{' '*20} the reduction of the data set took: {(end_time[58] - start_time[58]):.4f} seconds.")
else:
    print(f"\n ❌ reducing the combined data set is switched off, set 'reduce_data= True' if needed")


# Organize Data: Structure your folders to clearly categorize sick and non-sick patients AND build the segmentation masks for all immages
# Theese are binary (black&white) images that highlight the exact area of interest, >> this is already in the kaagle data

# section 2: check basic parameters for each given picture category ---------------------------------------------------------------------------------
if do_data_precheck:                                                                                                        #>> if data precheck is wanted
    success[5]= False
    success_coherence= np.zeros(len(new_sub2))
    success_blackW= np.zeros(len(new_sub2))
    success_outliers= np.zeros(len(new_sub2))
    print(f"\n{'='*50} start PRE-checks {'='*83}")                                                                               
    for mm, category in enumerate(new_sub2.values()):
        start_time[2] = time.time() 
        print(f"\n{'='*50} PRE-checks for category: {category} ")
        xray_folder_raw = os.path.join(base_path_raw_data, category, new_sub3[0])                                           #>> build the paths to the data
        masks_folder_raw = os.path.join(base_path_raw_data, category, new_sub3[1])
        metadata_file= os.path.join(base_path_raw_data, new_metadata_files[mm])
        try:
            metadata_df = pd.read_excel(metadata_file)                                                                      #>> load corresponding metadata file
        except FileNotFoundError:
            print(f" ❌ Error: The metadata file '{metadata_file}' was not found. Please update the path in the script")
            exit()        
        success_coherence[mm]= check_coherence(xray_folder_raw, masks_folder_raw, metadata_df)                              #>> Check 1: that masks, xrays and excel entries match for EACH category
        success_blackW[mm], inconsistent_masks= check_pixels_blackwhite(masks_folder_raw)                                   #>> Check 2: that all masks pictures contain black and white only

        brightness_threshold= (30, 220)                                                                                     #>> define thresholds for brightness and contrast checks                
        contrast_threshold=(0.1, 0.9)
        move_outliers= True                                                                                                 #>> move outliers in subfolder outliers=True or not 
        success_outliers, outliers= check_outliers(xray_folder_raw, brightness_threshold, contrast_threshold, move_outliers)      #>> Check 3: check for brightness and contrast outliers in the xrays

        end_time[2] = time.time()
        print(f"{' '*50} the pre check for {category} took: {(end_time[2] - start_time[2]):.4f} seconds.")
    if (success_coherence.all()== True and success_blackW.all()== True):                                                    #>> final test whether all steps in this section have been successful
        success[5]= True 
        print(f"\n ✅ {'='*46} all PRE-checks for all categories successful")
    else:
        print(f" ❌ Error: something went wrong with basic checks of images, please check!")
else:
    print(f"\n ❌ data precheck is switched off, set 'do_data_precheck= True' if needed")

# section 3-0: check for duplicates AND copy the preprocessed data WITHOUT the duplicates to the chosen folder node -------------------------------------------------
if check_duplicates1:
    success[6]= False
    success_copy_xrays= np.zeros(len(new_sub2))
    success_copy_masks= np.zeros(len(new_sub2))
    success_duplicates= np.zeros(len(new_sub2))
    print(f"\n{'='*50} start Duplicate removal separately for each category {'='*30}")
    for mm, category in enumerate(new_sub2.values()):                                                                           #>> for all categories of dataset
        start_time[3] = time.time()
        print(f"\n{'>'*50} searching for duplicates in category: {category}")
        xray_folder_raw = os.path.join(base_path_raw_data, category, new_sub3[0])                                           #>> create the input and output paths
        masks_folder_raw = os.path.join(base_path_raw_data, category, new_sub3[1])
        metadata_file= os.path.join(base_path_raw_data, new_metadata_files[mm])                                             #>> path where the excel file is to be found
        try:
            metadata_df = pd.read_excel(metadata_file)                                                                      #>> load corresponding excel metadata file
        except FileNotFoundError:
            print(f" ❌ Error: The metadata file '{metadata_file}' was not found! Please update the path in the script")
            exit()
        start_time[50] = time.time()
        #print("masks_folder_raw: ", masks_folder_raw)
        success_duplicates[mm], duplicates= check_duplicates(masks_folder_raw)                                              #>> check for duplicates in the masks folder, because this is faster and store them
        end_time[50] = time.time()
        print(f"{' '*50} the check for duplicates for {category} took: {(end_time[50] - start_time[50]):.4f} seconds\n")

        folder_No_duplicates= os.path.join(base_path_without_duplicates, category)                                          #>> Define and create the paths to the PRE-PROCESSED data
        xray_folder_No_duplicates = os.path.join(folder_No_duplicates, new_sub3[0])
        masks_folder_No_duplicates = os.path.join(folder_No_duplicates, new_sub3[1])
        new_metadata_file= os.path.join(base_path_without_duplicates, new_metadata_files[mm].split('.')[0] + '_noduplicates.xlsx')     #>> path + filename for cleaned Metadata file
        print("new_metadata_file: ", new_metadata_file)
        try:                                                                                                                #>> delete the target folder before cleaning duplicates
            shutil.rmtree(folder_No_duplicates)
            print(f" ✅ Successfully deleted existing folder: {folder_No_duplicates}")
        except FileNotFoundError:
            print(f" ℹ️ Folder did not exist, no deletion needed: {folder_No_duplicates}")
        except OSError as e:
            print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
            exit()
        
        # copy all xray data from the raw folder to the preprocessed folder  WITHOUT any duplicates ------------------------------------------------
        success_copy_xrays[mm], non_duplicate_files= copy_non_duplicates(duplicates, new_sub3[0], xray_folder_raw, xray_folder_No_duplicates)
               
        # copy all xray data from the raw folder to the preprocessed folder  WITHOUT any duplicates ------------------------------------------------
        success_copy_masks[mm], non_duplicate_files= copy_non_duplicates(duplicates, new_sub3[1], masks_folder_raw, masks_folder_No_duplicates)

        # create corresponding metadata DataFrame without any duplicates. the .PNG extension has to be specially treated otherwise nothing is found in meta file
        #cleaned_metadata_df = metadata_df[metadata_df[meta_column_name].isin(non_duplicate_files)]
        cleaned_metadata_df = metadata_df[metadata_df[meta_column_name].str.strip().str.lower().isin([f.split('.')[0].lower() for f in non_duplicate_files])]
        print(f"{'>'*10} Copying corresponding Metafile:{' '*14} {new_metadata_file} ")
        cleaned_metadata_df.to_excel(new_metadata_file, index=False)                                                        #>> save the cleaned DataFrame to a new Excel 
        
        end_time[3] = time.time()
        print(f"{' '*50} copying all non duplicates for {category} took: {(end_time[3] - start_time[3]):.4f} seconds.")
      
    # Here starts the safety check for images that occor in more than ONE category, this would distort our model training ------------------------------------------
    print(f"\n{'='*50} start safety check whether images occur in more than ONE category {'='*30}")
    start_time[51] = time.time()
    masks_folder_raw = os.path.join(base_path_without_duplicates)                                                           #>> create the input path to the duplicate checked folder    
    success_crosscheck, duplicates= check_duplicates2(masks_folder_raw, new_sub2, new_sub3[1])                              #>> cross-check for duplicates in all categories
    end_time[51] = time.time()
    print(f"{' '*50} the safety cross-check for duplicates over ALL categories took: {(end_time[51] - start_time[51]):.4f} seconds\n")
    if (success_copy_xrays.all()== True and success_copy_masks.all()== True and success_crosscheck):                        #>> final test whether all steps in this section have been successful
        success[6]= True                                                                                                    
        print(f" ✅ {'='*46} all duplicate images and masks within EACH category successfully removed AND EACH images is unique")
    else:
        print(f" ❌ Error: something went wrong with duplicate check & removal for EACH category, please check!")
else:
    print(f"\n ❌ duplicates check and removal per category is switched off, set 'check_duplicates1= True' if needed")  

# section 3-1: check for outliers AND copy the preprocessed data WITHOUT the outliers to the chosen folder node -------------------------------------------------
if check_outliers1:
    success[7]= False
    success_copy_outliers= np.zeros(len(new_sub2))
    success_copy_masks= np.zeros(len(new_sub2))
    print(f"\n{'='*50} start outlier check and removal separately for each category {'='*30}")
    try:                                                                                                                #>> delete the target folder before cleaning duplicates
            shutil.rmtree(base_path_without_outliers)
            print(f" ✅ Successfully deleted existing folder: {base_path_without_outliers}")
    except FileNotFoundError:
            print(f" ℹ️ Folder did not exist, no deletion needed: {base_path_without_outliers}")
    except OSError as e:
            print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
            exit()  

    for mm, category in enumerate(new_sub2.values()):                                                                       #>> for all categories of dataset
        start_time[60] = time.time()
        print(f"\n{'>'*50} searching for outliers in category: {category}")
        xray_folder_No_duplicates = os.path.join(base_path_without_duplicates, category, new_sub3[0])                       #>> create the input and output paths
        masks_folder_No_duplicates = os.path.join(base_path_without_duplicates, category, new_sub3[1])
        metadata_file= os.path.join(base_path_without_duplicates, new_metadata_files[mm])                                   #>> path where the excel file is to be found
        old_metadata_file= os.path.join(base_path_without_duplicates, new_metadata_files[mm].split('.')[0] + '_noduplicates.xlsx')    #>> path + filename for cleaned Metadata file
        new_metadata_file= os.path.join(base_path_without_outliers, new_metadata_files[mm].split('.')[0] + '_nooutliers.xlsx')        #>> path + filename for cleaned Metadata file
        try:
            metadata_df = pd.read_excel(old_metadata_file)                                                                      #>> load corresponding excel metadata file
        except FileNotFoundError:
            print(f" ❌ Error: The metadata file '{old_metadata_file}' was not found! Please update the path in the script")
            exit()
        
        folder_No_outliers= os.path.join(base_path_without_outliers, category)                                              #>> Define and create the paths to the PRE-PROCESSED data
        xray_folder_No_outliers = os.path.join(base_path_without_outliers, category, new_sub3[0])
        masks_folder_No_outliers = os.path.join(base_path_without_outliers, category, new_sub3[1])
            
        #print("new_metadata_file: ", new_metadata_file)
        os.makedirs(base_path_without_outliers, exist_ok=True)                                                              #>> create the new folder node
        
        success_copy_outliers[mm], outliers, non_outliers= check_outliers(xray_folder_No_duplicates, masks_folder_No_duplicates,     #>> check for brightness and contrast outliers in the xrays
                                                   xray_folder_No_outliers, masks_folder_No_outliers, 
                                                   brightness_threshold, contrast_threshold, move_outliers, new_sub3 )      
        print(f"{'>'*10} Copying corresponding Metafile:{' '*2} {new_metadata_file} \n")                                    #>> Copy the corresponding metadata file WITHOUT the outliers
        if move_outliers:
            cleaned_metadata_df = metadata_df[metadata_df[meta_column_name].str.strip().str.lower().isin([f.split('.')[0].lower() for f in non_outliers])]
            cleaned_metadata_df.to_excel(new_metadata_file, index=False)                                                    #>> save the cleaned DataFrame to a new Excel 
        else: 
            shutil.copyfile(old_metadata_file, new_metadata_file)                                                           #>> if no outliers are moved, just copy the metadata file as is        
        
        end_time[60] = time.time()
        print(f"{' '*50} copying all non outliers for {category} took: {(end_time[60] - start_time[60]):.4f} seconds.")
        
    if (success_copy_outliers.all()== True ):                                                                               #>> final test whether all steps in this section have been successful
        success[7]= True                                                                                                    
        print(f" ✅ {'='*46} all outlier images and masks within EACH category successfully removed")
    else:
        print(f" ❌ Error: something went wrong with outlier check & removal for EACH category, please check!")
else:
    print(f"\n ❌ outlier check and removal per category is switched off, set 'check_outliers1= True' if needed")   
   
# section 4: check resolution, resize pics if neccessary and copy directly to a new sub folder of processed data --------------------------------------------
if resize_resolution:
    success[8]= False
    success_resol_xrays= np.zeros(len(new_sub2))
    success_resol_masks= np.zeros(len(new_sub2))
    correct_res= []                                                                                                         #>> flag list whether the resolution is equal or not
    print(f"\n{'='*50} start Resolution harmonization {'='*68}")   
    try:                                                                                                                    #>> delete the target folder before cleaning resolution
        shutil.rmtree(base_path_resized)
        print(f" ✅ Successfully deleted existing folder: {base_path_resized}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {base_path_resized}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()
                                
    for mm, category in enumerate(new_sub2.values()):
        start_time[4] = time.time()
        print(f"\n{'>'*30} starting the resolution check and resizing of masks and xrays for: {category}        Go! and fetch a coffee!")
        xray_folder_No_outliers = os.path.join(base_path_without_outliers, category, new_sub3[0])                           #>> construct the paths
        masks_folder_No_outliers = os.path.join(base_path_without_outliers, category, new_sub3[1])
        xray_folder_resized = os.path.join(base_path_resized, category, new_sub3[0])                                        #>> construct the paths to resized pics
        masks_folder_resized = os.path.join(base_path_resized, category, new_sub3[1])
        old_metadata_file= os.path.join(base_path_without_outliers, new_metadata_files[mm].split('.')[0] + '_nooutliers.xlsx')  #>> path + filename for cleaned Metadata file
        new_metadata_file= os.path.join(base_path_resized, new_metadata_files[mm].split('.')[0] + '_resized.xlsx')          #>> path + filename for cleaned Metadata file

        success_resol_xrays[mm], resol_xrays= check_resolution(xray_folder_No_outliers)                                     #>> check the resolution of the xrays
        success_resol_masks[mm], resol_masks= check_resolution(masks_folder_No_outliers)                                    #>> check the resolution of the masks

        os.makedirs(base_path_resized, exist_ok=True)                                                                       #>> create the new folder node
        shutil.copyfile(old_metadata_file, new_metadata_file)                                                               #>> copy the metadata file as is to the resized folder
            
        if resol_xrays is not None and resol_masks is not None:                                                             #>> Downsize the higher resolution to match the lower one
            target_resolution = min(resol_xrays, resol_masks)
            print(f" ❌ The resolution between xrays and masks for {category} differ! X-rays: {resol_xrays} Masks: {resol_masks} ")                          
            print(f"\n--- start resizing xrays and masks of category: '{category}' to a uniform resolution of {target_resolution}")
            success_resol_xrays[mm]= resize_images(xray_folder_No_outliers, xray_folder_resized, target_resolution)        #>> call the downsize function
            success_resol_masks[mm]= resize_images(masks_folder_No_outliers, masks_folder_resized, target_resolution)
            correct_res.append(True)
        else:                                                                                                               #>> if something went wrong
            print(f"\n ❌ Skipping resizing for {category} due to inconsistent resolutions")

        end_time[4] = time.time()
        print(f"{' '*50} resizing of all pictures of {category} took: {(end_time[4] - start_time[4]):.4f} seconds.")

    if (success_resol_xrays.all()== True and success_resol_masks.all()== True):                                             #>> final test whether all steps in this section have been successful  
        success[8]= True
        print(f"\n ✅ {'='*46} all images of all categories successfully resolution checked and harmonized")
    else:
        print(f" ❌ Error: something went wrong with the resolution harmonization, please check!")
else:
    print(f"\n ❌ Image resolution check and harmonization is switched off, set 'resize_resolution= True' if needed") 

# section 5: crop the remaining xrays with their masks before all following steps -----------------------------------------------------------------------------
crop_masks
if crop_masks:                                                                                                              #>> if cropping is wanted
    success[9]= False
    success_crop_xrays= np.zeros(len(new_sub2))
    print(f"\n{'='*50} start mask cropping {'='*80}")
    try:                                                                                                                    #>> delete the target folder before mask cropping
        shutil.rmtree(base_path_cropped)
        print(f" ✅ Successfully deleted existing folder: {base_path_cropped}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {base_path_cropped}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()

    for mm, category in enumerate(new_sub2.values()):
        start_time[5] = time.time()
        print(f"\n{'>'*30} starting the cropping of the images with their masks for category: '{category}' Go! and fetch a coffee!")
        xray_folder_resized = os.path.join(base_path_resized, category, new_sub3[0])                                        #>> construct the paths to the input images
        masks_folder_resized = os.path.join(base_path_resized, category, new_sub3[1])
        xray_folder_cropped = os.path.join(base_path_cropped, category, new_sub3[0])                                        #>> construct the paths to processed pics

        image_size= None     
        success_crop_xrays[mm]= maskcrop_images(xray_folder_resized, masks_folder_resized, xray_folder_cropped, image_size, True)       #>> crop the xrays with its mask and resize
        
        end_time[5]= time.time()
        print(f"{' '*50} the cropping of the images with their masks for {category} took: {(end_time[5] - start_time[5]):.4f} seconds.")

    if (success_crop_xrays.all()== True):                                                                                   #>> final test whether all steps in this section have been successful
        success[9]= True
        print(f"\n ✅ {'='*46} all images of all categories successfully cropped with their masks")
    else:
        print(f" ❌ Error: something went wrong with the masks croping, please check!")
else:
    print(f"\n ❌ cropping of xrays is switched off, set 'crop_masks= True' if needed")

# section 6: normalize (scale the pixel values from 0 to 1) for better model training ------------------------------------------------------------------------
if normalize_pics:                                                                                                          #>> if normalization is wanted
    success[10]= False
    success_norma_xrays= np.zeros(len(new_sub2))
    print(f"\n{'='*50} start Normalization {'='*80}")
    try:                                                                                                                    #>> delete the target folder before normalize
        shutil.rmtree(base_path_normalized)
        print(f" ✅ Successfully deleted existing folder: {base_path_normalized}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {base_path_normalized}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()

    for mm, category in enumerate(new_sub2.values()):
        start_time[6] = time.time()
        print(f"\n{'>'*30} starting the normalization of the images for category: '{category}' Go! and fetch a coffee!")
        xray_folder_cropped = os.path.join(base_path_cropped, category, new_sub3[0])                                        #>> construct the paths
        xray_folder_normalized = os.path.join(base_path_normalized, category, new_sub3[0])                                  #>> construct the paths to normalized pics
        
        success_norma_xrays[mm]= normalize_images(xray_folder_cropped, xray_folder_normalized, '', True)                    #>> normalize the xrays to numpy arrays               
       
        end_time[6]= time.time()
        print(f"{' '*50} the normalization for {category} took: {(end_time[6] - start_time[6]):.4f} seconds.")

    if (success_norma_xrays.all()== True):                                                                                  #>> final test whether all steps in this section have been successful
        success[10]= True 
        print(f"\n ✅ {'='*46} all images of all categories successfully normalized. All normalized pictures are NUMPY ARRAYS now!")
    else:
        print(f" ❌ Error: something went wrong with the normalization, please check!")
else:
    print(f"\n ❌ normalization is switched off, set 'normalize_pics=True' if needed")

# section 7: data splitting of xrays in train, test etc. data ----------------------------------------------------------------------------------------------
if split_pics:                                                                                                              #>> if data set splitting is wanted
    success[11]= False
    success_split= np.zeros(len(new_sub2))
    print(f"\n{'='*50} start data splitting {'='*80}")
    try:                                                                                                                    #>> delete the target folder before splitting
        shutil.rmtree(base_path_split)
        print(f" ✅ Successfully deleted existing folder: {base_path_split}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {base_path_split}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()

    for mm, category in enumerate(new_sub2.values()):
        start_time[7] = time.time()
        print(f"\n{'>'*30} starting the data set splitting for category: '{category}' Go! and fetch a coffee!")
        xray_folder_normalized = os.path.join(base_path_normalized, category, new_sub3[0])                                  #>> construct the paths to normalized pics
        xray_folder_split = os.path.join(base_path_split, category, new_sub3[0])                                            #>> define the path to the splitted data set        
                
        success_split[mm] = split_data(xray_folder_normalized, xray_folder_split, split_factor, category, '', sub1, True)   #>> Split data
        
        end_time[7]= time.time()
        print(f"{' '*50} the data split for {category} took: {(end_time[7] - start_time[7]):.4f} seconds.")

    if (success_split.all()== True):                                                                                        #>> final test whether all steps in this section have been successful
        success[11]= True
        print(f"\n ✅ {'='*46} data sets of all categories successfully splitted")
    else:
        print(f" ❌ Error: something went wrong with the data splitting, please check!")
else:
    print(f"\n ❌ data split is switched off, set 'split_pics= True' if needed")


# section 8: Histogram adjustment (brightness&contrast) for each category based on the Train data, then applied to Val and test data as well------------------------
if histogram_adjust:                                                                                                        #>> if brightness adjustment is wanted
    success[12]= False
    success_bright= np.zeros(len(new_sub2))
    print(f"\n{'='*50} start Histogram adjustment {'='*80}")
    try:                                                                                                                    #>> delete the target folder before Histogram adjustment
        shutil.rmtree(base_path_histogram)
        print(f" ✅ Successfully deleted existing folder: {base_path_histogram}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {base_path_histogram}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()
        
    for mm, category in enumerate(new_sub2.values()):                                                                       #>> for ALL categories
        start_time[8] = time.time()
        xray_folder_split = os.path.join(base_path_split, category, new_sub3[0])                                            #>> construct the paths to splitted data set
        xray_folder_histogram = os.path.join(base_path_histogram, category, new_sub3[0])                                    #>> define the path to the splitted data set 
        mean_path= os.path.join(base_path_split, category, new_sub3[0], sub1[0])                                            #>> subfolder name to the images, that are used to calculate the Histogram mean
        reference_path= os.path.join(base_path_histogram, category)                                                         #>> subfolder name, where to save the Histogram maps

        print(f"\n{'>'*30} starting Histogram adjustment based on the '{new_sub3[0]}/{sub1[0]}' set of category: '{category}' Go! and fetch a coffee!")        
        success_bright[mm]= histogram_match(xray_folder_split, xray_folder_histogram, sub1, category, new_sub3[0], mean_path, reference_path, True)

        histplot_plot_folder = os.path.join(base_path_histogram, category, f"histogram_plots_{category}" )                  #>> create the path for the plots
        sample_size= 5                                                                                                      #>>  number of images from each category that shall be randomly selected and plotted
        plot_histograms(xray_folder_histogram, histplot_plot_folder, reference_path, sub1, category, sample_size)                                                   #>> call histogram plot function for optical result control
        
        end_time[8]= time.time()
        print(f"{' '*50} the Histogram adjustment for {category} took: {(end_time[8] - start_time[8]):.4f} seconds.")

    if (success_bright.all()== True):                                                                                        #>> final test whether all steps in this section have been successful
        success[12]= True
        print(f"\n ✅ {'='*46} all images of all categories successfully Histogram adjusted based on EACH Train set")
    else:
        print(f" ❌ Error: something went wrong with the Histogram adjustment, please check!")
else:
    print(f"\n ❌ Histogram adjustment is switched off, set 'histogram_adjust= True' if needed")
    

# section 9: Data Offline Augmentation: Creating new versions of images by applying transformations like ----------------------------------------------------------
#               rotations or flips to enable a better model training
if augment_pics:
    success[13]= False
    success_augment= np.zeros(len(new_sub2))
    try:                                                                                                                    #>> delete the target folder before augment
        shutil.rmtree(base_path_augmented)
        print(f" ✅ Successfully deleted existing folder: {base_path_augmented}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {base_path_augmented}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()
    print(f"\n{'='*50} start Augmentation {'='*80}")

    for mm, category in enumerate(new_sub2.values()):
        start_time[13] = time.time()
        print(f"\n{'>'*30} starting the data set augmentation for category: '{category}' Go! and fetch a coffee!")
        xray_folder_histogram = os.path.join(base_path_histogram, category, new_sub3[0], sub1[0])                           #>> define the path to the input folders with the Train data 
        xray_folder_augmented = os.path.join(base_path_augmented, category, new_sub3[0], sub1[0])                           #>> construct the path for the output data
        np.random.seed(42)                                                                                                  #>> choose a start value (seed) for randomization
        success_augment[mm]= augment_images(xray_folder_histogram, xray_folder_augmented, 'flip_hori', True )                   #>> flip images hoizontal
        for ii in range(0,1,1):                                                                                             #>> do several rotations
            angle1= np.random.randint(-20, 20)                                                                              #>> chose a random angle to rotate
            success_augment[mm]= augment_images(xray_folder_histogram, xray_folder_augmented, 'rotate', True, angle1 )          #>> rotate with angle1

        for ii in range(0,1,1):                                                                                             #>> do several contrast changes
            contrast1= np.round(np.random.uniform(0.5, 1.5), 4)                                                             #>> chose a random contrast factor
            success_augment[mm]= augment_images(xray_folder_histogram, xray_folder_augmented, 'contrast', True, contrast1)      #>> create new image set with contrast factor

        for ii in range(0,1,1):                                                                                             #>> do several brightness changes
            brightness1= np.round(np.random.uniform(-0.25, +0.25), 4)                                                       #>> chose a random brightness scale factor
            success_augment[mm]= augment_images(xray_folder_histogram, xray_folder_augmented, 'brightness', True, brightness1)  #>> create new image set with added delta value 

        for ii in range(0,1,1):                                                                                             #>> do several zoom changes
            zoom1= np.round(np.random.uniform(1.05, 1.3), 4)                                                                #>> chose a random zoom scale factor
            success_augment[mm]= augment_images(xray_folder_histogram, xray_folder_augmented, 'zoom', True, zoom1)              #>> create new zoomed image set

        for ii in range(0,1,1):                                                                                             #>> do several crop changes
            crop1= np.round(np.random.uniform(0.6, 0.95), 4)                                                                #>> chose a random crop portion factor (0<x<1)
            success_augment[mm]= augment_images(xray_folder_histogram, xray_folder_augmented, 'crop', True, crop1)              #>> create new cropped image set

        end_time[13]= time.time()
        print(f"{' '*50} the data augmentation for {category} took: {(end_time[13] - start_time[13]):.4f} seconds.")

    if (success_augment.all()== True):                                                                                      #>> final test whether all steps in this section have been successful
        success[13]= True
        print(f"\n ✅ {'='*46} successfully generated augmentations of all images of all categories")
    else:
        print(f" ❌ Error: something went wrong with the image augmentation, please check!")
else:
    print(f"\n ❌ augmentation is switched off, set 'augment_pics= True' if needed")


# section 10: convert all .npy images of a given folder tree into one dimensional .npy create one .csv per category and subcategory and store it in an output_folder
if save_npy:                                                                                                               #>> if csv export is wanted
    success[14]= False
    success_csv= np.zeros(len(new_sub2))
    csv_folder= Path(base_path_csvs)                                                                                        #>> construct the paths to the csvs
    print(f"\n{'='*50} start image conversion into .npy files {'='*80}")
    try:                                                                                                                    #>> delete the target folder before create the csv files
        shutil.rmtree(base_path_csvs)
        print(f" ✅ Successfully deleted existing folder: {base_path_csvs}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {base_path_csvs}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()
    csv_folder.mkdir(parents=True, exist_ok=True)
        
    for mm, category in enumerate(new_sub2.values()):                                                                       #>> for ALL categories
        start_time[14] = time.time()        
        xray_folder_histogram = os.path.join(base_path_histogram, category, new_sub3[0])                                    #>> define the path to the histogram matched data set 
                
        print(f"\n{'>'*30} starting image conversion into .npy files for category: '{category}' Go! and fetch a coffee!")        
        success_csv[mm]= save_images_to_npy(xray_folder_histogram, csv_folder, sub1, category)

        end_time[14]= time.time()
        print(f"{' '*50} the image conversion into .npy files for {category} took: {(end_time[14] - start_time[14]):.4f} seconds.")

    if (success_csv.all()== True):                                                                                          #>> final test whether all steps in this section have been successful
        success[14]= True
        print(f"\n ✅ {'='*46} all images of all categories converted into .npy files")
    else:
        print(f" ❌ Error: something went wrong with the image conversion into .npy files, please check!")
else:
    print(f"\n ❌ image conversion into .npy files is switched off, set 'save_npy= True' if needed")


end_time99 = time.time()
print(f"\n The whole program took {(end_time99 - start_time[99]):.4f} seconds.  This is the success vector: \n", success)


"""
Things that will be implemented in another main_cov19_models.py source >> these have to be implemented in a new main...py file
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