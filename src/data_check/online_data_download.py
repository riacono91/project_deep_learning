"""
# project: cov-19
# project mentor: 
# project team: Rita, Nizar, Stephen
# project kick off: 2025-08-11
# verion: 2025-08-28 
# Type: function
# Task: this file is a collection of functions to online download and combine image data sets for this project
# 
#
# variables section: -------------------------------------------------------------------------------------------------------
#
#
# remark section: ----------------------------------------------------------------------------------------------------------
# It uses the kaggle CLI method because the simple kaggle commands seem to fail
# the user who runs this function has to have a valid kaggle token in the file:  C:/Users/username/.kaggle/kaggle.json
#
"""
import pandas as pd
import subprocess
import kagglehub
import shutil                                                                   #>> lib for higher-level file operations, copying and deleting entire directories etc
import os                                                                       #>> lib to interact with the OP-system, creating directories, listing files etc
from typing import List, Dict, Union
import random


def online_data_download(base_path_download, dataset_name):
    """
    # Type: function
    # Task: this function downloads the complete covid-19 dataset zip file from the kaggle page, uncompresses it
    # and installs it at the given path
    #
    # variables section: -------------------------------------------------------------------------------------------------------
    # base_path_download= complete folder name in which folder the downloaded data has to be stored
    # dataset_name= URL from which the data set has to be downloaded
    # 
    # success1= bool value, whether the function completed the task successful(True)
    #
    # remark section: ----------------------------------------------------------------------------------------------------------
    #
    """
    success1= False
    try:
        print(f"\nAttempting to download dataset: {dataset_name} using simple kagglehub...")
        download_path = kagglehub.dataset_download(dataset_name, path= base_path_download)
        print(f"\nNew raw dataset downloaded from kaggle and extracted to: {download_path}")
        success1= True
    except kagglehub.exceptions.KaggleApiHTTPError as e:                                                                            #>> if simple direct download from kagglehub fails
        print(f"\n ❌ Could not download from Kaggle Hub directly! > Falling back to Kaggle CLI...")
        try:
            # Use the kaggle CLI command as a fallback
            cli_command = ["kaggle", "datasets", "download", dataset_name, "-p", base_path_download, "--unzip"]
            # Added `encoding='utf-8'` to handle UnicodeDecodeError
            process = subprocess.run(cli_command, check=True, capture_output=True, text=True, encoding='utf-8')
            print(" ✅ Kaggle CLI download successful.")
            print("Output:", process.stdout)
            print("Errors:\n", process.stderr)
            success1= True
        except subprocess.CalledProcessError as e:
            print(f"\n ❌ Error: Kaggle CLI failed too. Details:")
            print("Return Code:", e.returncode)
            print("STDOUT:", e.stdout)
            print("STDERR:", e.stderr)
            exit()
        except FileNotFoundError:
            print("\n ❌ Error: The 'kaggle' command was not found. Please ensure the Kaggle API is installed and in your system's PATH.")
            exit()
    except Exception as e:
        print(f"\n ❌ An unexpected error occurred during download: {e}")
        exit()
    
    return(success1)


def recombine_covid_qu_ex(input_path, output_path, help_sub1, help_sub2, help_sub3, sub_path_origin, sub_path_target):
    """
    # project: cov-19
    # project mentor: 
    # project team: Rita, Nizar, Stephen
    # project kick off: 2025-08-29
    # verion: 2025-08-29
    # Type: function
    # Task: this function takes the downloaded dataset from the COVID-QU-Ex Dataset and:
    # a) takes the subfolder tree: Lung Segmentation Data of the COVID-QU-Ex Dataset only
    # b) in this subfolder tree it recombines the train, test, val subfolders back into ./data/download/raw_COVID-QU-Ex folder tree with the
    #       subfolders COVID-19, Non-COVID, Normal  
    # 
    # 
    # variables section: -------------------------------------------------------------------------------------------------------
    # input_path= complete folder root name of downloaded data set folder tree COVID-QU-Ex
    # output_path= complete folder root name for recombined data set folder tree of COVID-QU-Ex
    # name_ext= string with the name extension of the new folder where the combined data shall be copied to
    # help_sub1= dictionary with the names of the subfolder names for data split
    # help_sub2= dictionary with the names of the categories of pics (names of category folders)
    # help_sub3= dictionary with the folder names of the images, masks, lung-masks etc
    # sub_path_origin= string with name of subpath that shall be recombined
    # sub_path_target= string with name of subpath where to copy the data set to
    # 
    # success1= bool value, whether the function completed the task successful(True)
    #
    # copywrite section: ----------------------------------------------------------------------------------------------------------
    # [1] A. M. Tahir, M. E. H. Chowdhury, A. Khandakar, Y. Qiblawey, U. Khurshid, S. Kiranyaz, N. Ibtehaz, M. S. Rahman, S. Al-Madeed, S. Mahmud, M. Ezeddin, K. Hameed, and T. Hamid, 
    #   “COVID-19 Infection Localization and Severity Grading from Chest X-ray Images”, Computers in Biology and Medicine, vol. 139, p. 105002, 2021, https://doi.org/10.1016/j.compbiomed.2021.105002.
    # [2] Anas M. Tahir, Muhammad E. H. Chowdhury, Yazan Qiblawey, Amith Khandakar, Tawsifur Rahman, Serkan Kiranyaz, Uzair Khurshid, Nabil Ibtehaz, Sakib Mahmud, and Maymouna Ezeddin, “COVID-QU-Ex .”
    #   Kaggle, 2021, https://doi.org/10.34740/kaggle/dsv/3122898.
    # [3] T. Rahman, A. Khandakar, Y. Qiblawey A. Tahir S. Kiranyaz, S. Abul Kashem, M. Islam, S. Al Maadeed, S. Zughaier, M. Khan, M. Chowdhury, "Exploring the Effect of Image Enhancement Techniques 
    #   on COVID-19 Detection using Chest X-rays Images," Computers in Biology and Medicine, p. 104319, 2021, https://doi.org/10.1016/j.compbiomed.2021.104319.
    # [4] A. Degerli, M. Ahishali, M. Yamac, S. Kiranyaz, M. E. H. Chowdhury, K. Hameed, T. Hamid, R. Mazhar, and M. Gabbouj, "Covid-19 infection map generation and detection from chest X-ray images," 
    #   Health Inf Sci Syst 9, 15 (2021), https://doi.org/10.1007/s13755-021-00146-8.
    # [5] M. E. H. Chowdhury, T. Rahman, A. Khandakar, R. Mazhar, M. A. Kadir, Z. B. Mahbub, K. R. Islam, M. S. Khan, A. Iqbal, N. A. Emadi, M. B. I. Reaz, M. T. Islam, "Can AI Help in Screening Viral 
    #    and COVID-19 Pneumonia?," IEEE Access, vol. 8, pp. 132665-132676, 2020, https://doi.org/10.1109/ACCESS.2020.3010287.
    #
    """
    success1= False
    path= (os.path.join(input_path, sub_path_origin))                                                           #>> create the path where the data is, that shall be recombined    
    #print(f"path: {path}    sub_path_target: {sub_path_target}   output_path:  {output_path}  ")
    try:                                                                                                        #>> delete the complete target folder before saving the recombined data
        shutil.rmtree(output_path)
        print(f" ✅ Successfully deleted existing folder: {output_path}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {output_path}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()
                                      
    for name3 in help_sub3.values():                                                                            #>> for all subfolders in level 3
        for name2 in help_sub2.values():                                                                        #>> for all subfolders in level 2
            for name1 in help_sub1.values():                                                                    #>> for all subfolders in level 1
                copy_p= os.path.join(path, name1, name2, name3)                                                 #>> build the actual path which has to be copied
                
                all_files = [f for f in os.listdir(copy_p) ]                                                    #>> Get all the files from copy_p folder
                if not all_files:                                                                               #>> if no files are in the actual folder
                    print(f" ❌ No files found in '{copy_p}' ")
                    return (success1)               
                total_files = len(all_files)                                                                    #>> Calculate the number of total files in the folder

                target_path= os.path.join(output_path, sub_path_target, name2, name3)                          #>> build the actual path to which recombined data has to be copied                  
                os.makedirs(target_path, exist_ok=True)                                                         #>> Create the target directory if it doesn't exist
                print(f"{'>'*10} copy {total_files: 10.0f} files from: {copy_p}\n {' '*31}to>>>: {target_path}  ")
                copied_files= 0
                
                for filename in all_files:                                                                      #>> Copy all files from this subfolder 
                    shutil.copy(os.path.join(copy_p, filename), target_path)
                    copied_files += 1
                
                if (total_files == copied_files):                                                               #>> safety check for copy success
                    print(f" ✅ all: {total_files} files successfully copied")
                    success1= True
                else:
                    print(f" ❌ file copy went wrong! from {total_files} only {copied_files} have been copied\n")
    return (success1)


  # b) then renames the folder "lung masks" into "masks"
    # c) then combines the raw data folder with the COVID-QU-Ex folder into a new folder tree with the root "raw_combined"
  


def reduce_filenumber(input_path, output_path, howmany, sub2= None, sub3= None, excel_files=None, meta_column_name=None):
    """
    # project: cov-19
    # project mentor: 
    # project team: Rita, Nizar, Stephen
    # project kick off: 2025-08-18
    # verion: 2025-09-05
    # Type: function
    # Task: 
    # a) this function takes the downloaded main dataset and copies ONLY the FIRST howmany files of EACH subfolder and copies
    #       those to the output_path folder tree with exact same subfolder structure
    # b) updates all found excel image list files as well.
    # 
    # 
    # variables section: -------------------------------------------------------------------------------------------------------
    # input_path= complete folder name root of data set folder tree to be copied
    # output_path= complete folder name root where to copy resulting folder tree to
    # howmany= number of files from each subfolder, that shall be copied, 0 means ALL !
    # sub2= dictionary with the names of the second subfolder level
    # sub3= dictionary with the names of the second subfolder level
    # excel_files= dictionary with all excel files that have to be updated
    # meta_column_name= string with name of the column in the excel files that contains the image names
    #   
    # success1= bool value, whether the function completed the task successful(True)
    #
    # copywrite section: ----------------------------------------------------------------------------------------------------------
    # 
    """
    success1= False
    try:                                                                                                            #>> delete the output folder at the start of each run
        shutil.rmtree(output_path)
        print(f" ✅ Successfully deleted existing folder: {output_path}")
    except FileNotFoundError:
        print(f" ℹ️ Target folder did not exist, no deletion needed: {output_path}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()
    #print(f"input_path: {input_path}    output_path: {output_path}  ")   
    excel_to_subfolder = {}
    for excel_file in excel_files:                                                                                  #>> create the mapping from Excel filename to subfolder name 
        base_name = excel_file.split('.')[0]                                                                        #>> Extract the base name from the each Excel file > no extension        
        for sub_name in sub2.values():                                                                              #>> Find the corresponding subfolder name in sub2 dictionary values
            if base_name in sub_name:
                excel_to_subfolder[excel_file] = sub_name
                break
    print(f"--- file reduction from: {input_path}     to>>> {output_path}")
    for metadata_file in excel_files:
        try:
            metadata_path = os.path.join(input_path, metadata_file)                                                 #>> Construct the path to the Excel metadata file
            df = pd.read_excel(metadata_path)
            
            subfolder_name = excel_to_subfolder.get(metadata_file)                                                  #>> extract the subfolder for this metafile
            if not subfolder_name:
                print(f" ❌ Subfolder mapping not found for {metadata_file}")
                continue
            
            all_source_files_metadata = [f"{fname}.png" for fname in df[meta_column_name].values]                   #>> create a list of all image names in the excel file            
            if not all_source_files_metadata:                                                                       #>> check if at least one image name is in the list
                print(f" ❌ No filenames found in '{metadata_file}' metadata. Skipping.")
                continue

            actual_files_on_disk = [f for f in os.listdir(os.path.join(input_path, subfolder_name, sub3[0])) if f in all_source_files_metadata]     #>> check that ALL these image files exist on disk            
            if not actual_files_on_disk:                                                                            #>> if no images has been found on disc
                print(f" ❌ No matching files found on disk for '{metadata_file}'. Skipping.")
                continue

            num_to_select = len(actual_files_on_disk) if howmany == 0 else min(howmany, len(actual_files_on_disk))  #>> select the number of files to copy
            random.seed(42)
            files_to_copy = random.sample(actual_files_on_disk, num_to_select)                                      #>> randomly select the number of files to copy

            dest_images_path = os.path.join(output_path, subfolder_name, sub3[0])                                   #>> create the path names
            dest_masks_path = os.path.join(output_path, subfolder_name, sub3[1])
            dest_metadata_path = os.path.join(output_path, metadata_file)

            os.makedirs(dest_images_path, exist_ok=True)                                                            #>> create the folders
            os.makedirs(dest_masks_path, exist_ok=True)
            
            print(f" ✅ Processing {subfolder_name}: random copy {num_to_select} files out of {len(actual_files_on_disk)}")
            
            for filename in files_to_copy:                                                                          #>> for all files to copy
                source_image_path = os.path.join(input_path, subfolder_name, sub3[0], filename)                     #>> create the path names to the actual files
                source_mask_path = os.path.join(input_path, subfolder_name, sub3[1], filename)
                dest_image_path = os.path.join(dest_images_path, filename)
                dest_mask_path = os.path.join(dest_masks_path, filename)
                
                try:
                    shutil.copy(source_image_path, dest_image_path)                                                 #>> copy image file
                    shutil.copy(source_mask_path, dest_mask_path)                                                   #>> copy mask file
                except Exception as e:
                    print(f" ❌ Error copying file '{filename}': {e}")

            base_names_to_keep = {os.path.splitext(f)[0] for f in files_to_copy}                                    #>> Filter the DataFrame to keep only the selected files
            df_reduced = df.loc[df[meta_column_name].isin(base_names_to_keep)].copy()
            df_reduced.to_excel(dest_metadata_path, index=False)
            
            #print(f" df_reduced: {df_reduced.shape[0]} rows, length is: {len(df_reduced)}")
            print(f" ✅ Successfully updated and saved metadata to: {dest_metadata_path}")
            
        except FileNotFoundError:
            print(f" ❌ Metadata file not found: {metadata_file}. Skipping this category.")
        except Exception as e:
            print(f" ❌ An error occurred while processing {metadata_file}: {e}")
    success1= True                  
    return (success1)


def integrate_covid_qu_ex(input_path1, input_path2, output_path, howmany, meta_column_name=None, help_sub2= None, help_sub3=None, 
                          cross_reference_sub2= None, cross_reference_sub3= None):
    """
    # project: cov-19
    # project mentor: 
    # project team: Rita, Nizar, Stephen
    # project kick off: 2025-08-18
    # verion: 2025-09-05
    # Type: function
    # Task: 
    # a) this function takes the RECOMBINED second data set COVID-QU-Ex and randomly integrates "howmany" files of EACH category
    #       into the corresponding category of the MAIN data set
    # b) adds the integrated filenames to the metadata excel files of the MAIN data set as well
    # 
    # 
    # variables section: -------------------------------------------------------------------------------------------------------
    # input_path1= complete root folder name of MAIN data set to be copied
    # input_path2= complete root folder name of COVID-QU-Ex data set to be copied
    # output_path1= complete root folder name where to copy resulting folder tree to
    # howmany= number of files from each subfolder, that shall be copied, 0 means ALL !
    # sub2= dictionary with the names of categories of the MAIN data set
    # sub3= dictionary with the names of subfolders of EACH category of MAIN data set
    # excel_files= dictionary with all excel files that have to be updated
    # meta_column_name= string with name of the column in the excel files that contains the image names
    # help_sub2= dictionary with the names of categories of the Covid-QU-Ex data set 
    # help_sub3= dictionary with the names of subfolders of EACH category of the Covid-QU-Ex data set
    # cross_reference_sub2= cross references which category of COVID-QU-Ex goes to which of MAIN
    # cross_reference_sub3= cross references which sub category of COVID-QU-Ex goes to which of MAIN
    #  
    # success1= bool value, whether the function completed the task successful(True)
    #
    # copywrite section: ----------------------------------------------------------------------------------------------------------
    # 
    """
    success1= False
    #print(f"input_path2: {input_path2}    output_path2:  {output_path}  ")
    try:                                                                                                            #>> delete the output folder at the start of each run
        shutil.rmtree(output_path)
        print(f" ✅ Successfully deleted existing folder: {output_path}")
    except FileNotFoundError:
        print(f" ℹ️ Target folder did not exist, no deletion needed: {output_path}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()
    #print(f"cross_reference_sub2: {cross_reference_sub2}  cross_reference_sub3: {cross_reference_sub3}  ")
    
    if not os.path.exists(input_path1):                                                                             #>> check existence of MAIN source folder
        print(f" ❌ Error: The source folder '{input_path1}' does not exist")
    else:
        try:
            if os.path.exists(output_path):                                                                         #>> remove destination folder if already existing
                print(f"Removing existing destination folder: {output_path}")
                shutil.rmtree(output_path)

            print(f"{'>'*11} start to copy all files from: {input_path1}\n {' '*34}to>>>: {output_path}  ")
            shutil.copytree(input_path1, output_path)                                                               #>> shutil.copytree() copies the entire directory tree
            print(f" ✅ Copying complete!")

        except OSError as e:
            print(f" ❌ Error: {e}")
            print("Please check your file paths and permissions.")

    # here starts the copying of the second data set into the data already in output_path folder
    for i2, name2 in enumerate(help_sub2.values()):                                                                 #>> for all categories of the COVID-QU-Ex data set
        main_category_name= cross_reference_sub2.get(name2)
        if not main_category_name:
            print(f" ❌ Skipping category '{name2}': No fitting category for MAIN data set found") 
            continue
        metadata_file_name = f"{main_category_name}.metadata.xlsx"                                                  #>> Determine the Excel metadata file path
        metadata_path = os.path.join(output_path, metadata_file_name)

        if not os.path.exists(metadata_path):
            print(f" ❌ Metadata file not found for '{main_category_name}' can not update Excel file")
            continue
        
        for i3, name3 in enumerate(help_sub3.values()):                                                             #>> for all subfolders of the categories of the COVID-QU-Ex data set
            new_filenames_for_excel = []                                                                            #>> prepare list to store all the file names to add to excel
            source_p= os.path.join(input_path2, name2, name3)                                                       #>> build the actual path FROM which has to be copied            
            target_path= os.path.join(output_path, cross_reference_sub2[name2], cross_reference_sub3[name3])        #>> build the actual path TO which has to be copied
                
            all_source_files = [f for f in os.listdir(source_p) if os.path.isfile(os.path.join(source_p, f))]       #>> Get all the files from copy_p folder
            if not all_source_files:                                                                                #>> warn if no files are in the actual folder
                print(f" ❌ No files found in '{source_p}' ")
                continue               
            total_files = len(all_source_files)                                                                     #>> Calculate the number of total files in the folder
            num_to_select = len(all_source_files) if howmany == 0 else min(howmany, len(all_source_files))          #>> select the number of files to keep from EACH folder
            random.seed(42)                                                                                         #>> choose a start value (seed) for randomization
            files_to_copy = random.sample(all_source_files, num_to_select)                                          #>> randomly select the files to copy from this list
            
            os.makedirs(target_path, exist_ok=True)                                                                 #>> Create the target directory if it doesn't exist
            print(f"{'>'*10} start to integrate {num_to_select: 10.0f} files from: {source_p}\n {' '*45}to>>>: {target_path}  ")
            copied_files= 0            
            for filename in files_to_copy:                                                                          #>> Copy all files from this subfolder 
                #print("filename: ", filename)
                try:
                    shutil.copy(os.path.join(source_p, filename), target_path)                                      #>> copy the file to target folder
                    copied_files += 1
                    new_filenames_for_excel.append(os.path.splitext(filename)[0])                                   #>> Append the base name to list for later Excel update
                except Exception as e:
                    print(f" ❌ Error copying file '{filename}': {e}")
           
            if (num_to_select == copied_files):                                                                     #>> safety check for copy success
                print(f" ✅ all: {num_to_select} files successfully integrated")
            else:
                print(f" ❌ file copy went wrong! from {num_to_select} only {copied_files} have been copied\n")
    
            if new_filenames_for_excel and i3==0:                                                                   #>> only for the loop "images" apend the names of all integrated files at the end of the respective Excel file
                try:
                    print(f"--- Updating metadata file: {metadata_file_name} for integrated {name3}")                
                    existing_df = pd.read_excel(metadata_path)                                                      #>> Read the existing Excel file                
                    new_data = pd.DataFrame({meta_column_name: new_filenames_for_excel})                            #>> Create a DataFrame for the new files
                    updated_df = pd.concat([existing_df, new_data], ignore_index=True)                              #>> Concatenate the existing and new data
                    updated_df.to_excel(metadata_path, index=False)                                                 #>> Save the combined DataFrame back to the Excel file
                    print(f" ✅ Successfully updated '{metadata_file_name}' with {len(new_filenames_for_excel)} new entries")
                    success1 = True

                except Exception as e:
                    print(f" ❌ An error occurred while updating the metadata file: {e}")
                    success1 = False
    
    return (success1)


def change_categories(input_path, output_path, input_sub2= None, input_sub3= None, cross_reference_sub2= None, cross_reference_sub3= None):
    """
    # project: cov-19
    # project mentor: 
    # project team: Rita, Nizar, Stephen
    # project kick off: 2025-08-18
    # verion: 2025-09-05
    # Type: function
    # Task: 
    # a) this function takes a dataset folder tree input_path and copies all categories of it to a new folder output_path
    #  with other category names and number according to the given cross-reference dictionary
    # b) takes the corresponding excel metadata files too and combines them according to the cross reference table and renames them as well
    # 
    # 
    # variables section: -------------------------------------------------------------------------------------------------------
    # input_path= complete root folder name of data set who's categories has to be renamed and recombined
    # output_path= complete root folder name where to copy resulting folder tree to
    # input_sub2= dictionary with the names of categories of the original data set
    # input_sub3= dictionary with the names of subfolders of EACH category of original data set
    # cross_reference_sub2= cross references which category of the original dataset goes to which of the manipulated dataset
    # cross_reference_sub3= cross references which sub category of the original dataset goes to which of the manipulated dataset
    #  
    # success1= bool value, whether the function completed the task successful(True)
    #
    # copywrite section: ----------------------------------------------------------------------------------------------------------
    # 
    """
    success1= False
    #print(f"input_path: {input_path}    output_path:  {output_path}  ")
    #print(f"cross_reference_sub2: {cross_reference_sub2}  cross_reference_sub3: {cross_reference_sub3}  ")
    #print(f"input_sub2: {input_sub2}  output_sub3: {output_sub3}  ")
    
    if not os.path.exists(input_path):                                                                             #>> check existence of MAIN source folder
        print(f" ❌ Error: The source folder '{input_path}' does not exist")
    else:
        try:
            if os.path.exists(output_path):                                                                         #>> remove destination folder if already existing
                print(f"Removing existing destination folder: {output_path}")
                shutil.rmtree(output_path)

            #print(f"{'>'*11} start to copy all files from: {input_path}\n {' '*34}to>>>: {output_path}  ")
            # shutil.copytree() copies the entire directory tree
            #shutil.copytree(input_path, output_path)
            #print(f" ✅ Copying complete!")

        except OSError as e:
            print(f" ❌ Error: {e}")
            print("Please check your file paths and permissions.")

    for i2, name2 in enumerate(input_sub2.values()):                                                                #>> for all categories of the input data set
        output_category_name= cross_reference_sub2.get(name2)                                                       #>> get the corresponding output category 
        #print(f"output_category_name: , {output_category_name}, name2: , {name2}")

        if not output_category_name:
            print(f" ❌ Skipping category '{name2}': No fitting category data set found") 
            continue
        metadata_file_output_name = f"{output_category_name}.metadata.xlsx"                                         #>> Determine the output Excel metadata file path
        metadata_output_path = os.path.join(output_path, metadata_file_output_name)
        metadata_file_input_name = f"{name2}.metadata.xlsx"                                                         #>> Determine the input Excel metadata file path
        metadata_input_path = os.path.join(input_path, metadata_file_input_name)
        #print(f"metadata_input_path: , {metadata_input_path},  metadata_output_path, {metadata_output_path} \n" )

        if not os.path.exists(metadata_input_path):
            print(f" ❌ Metadata file not found for '{metadata_input_path}' can not update Excel file")
            continue
       
        for i3, name3 in enumerate(input_sub3.values()):                                                            #>> for all subfolders of the categories of the input data set
            new_filenames_for_excel = []                                                                            #>> prepare list to store all the file names to add to excel
            source_p= os.path.join(input_path, name2, name3)                                                       #>> build the actual path FROM which has to be copied            
            target_path= os.path.join(output_path, cross_reference_sub2[name2], cross_reference_sub3[name3])        #>> build the actual path TO which has to be copied
                
            all_source_files = [f for f in os.listdir(source_p) if os.path.isfile(os.path.join(source_p, f))]       #>> Get all the files from copy_p folder
            if not all_source_files:                                                                                #>> warn if no files are in the actual folder
                print(f" ❌ No files found in '{source_p}' ")
                continue               
            total_files = len(all_source_files)                                                                     #>> Calculate the number of total files in the folder
                       
            os.makedirs(target_path, exist_ok=True)                                                                 #>> Create the target directory if it doesn't exist
            print(f"\n{'>'*10} start to copy {total_files: 10.0f} files from: {source_p}\n {' '*40}to>>>: {target_path}  ")
            copied_files= 0
            #print(f"source_p: , {source_p},    target_path: {target_path}")
                     
            for filename in all_source_files:                                                                       #>> Copy all files from this subfolder 
                #print("filename: ", filename)
                try:
                    shutil.copy(os.path.join(source_p, filename), target_path)                                      #>> copy the file to target folder
                    copied_files += 1
                    new_filenames_for_excel.append(os.path.splitext(filename)[0])                                   #>> Append the base name to list for later Excel update
                except Exception as e:
                    print(f" ❌ Error copying file '{filename}': {e}")
           
            if (total_files == copied_files):                                                                       #>> safety check for copy success
                print(f" ✅ all: {total_files} files successfully integrated")
            else:
                print(f" ❌ file copy went wrong! from {total_files} only {copied_files} have been copied\n")

    print("\n" + ">"*10 + " Starting metadata file consolidation...")
    combined_metadata_dfs = {}    
    for original_category, new_category in cross_reference_sub2.items():
        metadata_input_path = os.path.join(input_path, f"{original_category}.metadata.xlsx")
        
        if os.path.exists(metadata_input_path):
            try:
                df = pd.read_excel(metadata_input_path)                                                             #>> Read the metadata file for the current original category
                if new_category not in combined_metadata_dfs:                                                       #>> If tnew_category appears for the first time
                    combined_metadata_dfs[new_category] = []                                                        #>> create an empty list
                combined_metadata_dfs[new_category].append(df)                                                      #>> Append the DataFrame to the list for the corresponding new category                
            except Exception as e:
                print(f" ❌ Error reading metadata file '{metadata_input_path}': {e}")
        else:
            print(f" ❌ Warning: Metadata file not found for '{original_category}'")
    
    for new_category, dfs_to_combine in combined_metadata_dfs.items():                                              #>> write the collected metadata for the each new category to its new meta file
        if not dfs_to_combine:                                                                                      #>> if there is no meta data just continue
            continue

        combined_df = pd.concat(dfs_to_combine, ignore_index=True)                                                  #>> concat one meta set after the other
        metadata_output_path = os.path.join(output_path, f"{new_category}.metadata.xlsx")                           #>> build the new output path        
        try:
            combined_df.to_excel(metadata_output_path, index=False)
            success1 = True
            print(f" ✅ successful Combined and saved metadata to: {metadata_output_path}")
        except Exception as e:
            print(f" ❌ An error occurred while saving the combined metadata file: {e}")
            success1 = False

    return (success1)


