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
import subprocess
import kagglehub
import shutil                                                                   #>> lib for higher-level file operations, copying and deleting entire directories etc
import os                                                                       #>> lib to interact with the OP-system, creating directories, listing files etc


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



def reduce_filenumber(input_path, output_path, sub1= None, sub2= None, sub3= None, excel_files=None, pic_subf_xrays=None, pic_subf_masks=None):
    """
    # project: cov-19
    # project mentor: 
    # project team: Rita, Nizar, Stephen
    # project kick off: 2025-08-29
    # verion: 2025-08-28
    # Type: function
    # Task: this function takes the downloaded dataset from the COVID-QU-Ex Dataset and:
    # a) recombines the train, test, val subfolders back into ./data/download/raw_COVID-QU-Ex folder tree with the
    #       subfolders COVID-19, Non-COVID, Normal
    # b) then renames the folder "lung masks" into "masks"
    # c) then combines the raw data folder with the COVID-QU-Ex folder into a new folder tree with the root "raw_combined"
    # 
    # 
    # variables section: -------------------------------------------------------------------------------------------------------
    # input_path= complete folder name root of data set folder tree to be copied
    # output_path= complete folder name root where to copy resulting folder tree to
    # howmany= number of files from each subfolder, that shall be copied, 0 means ALL !
    # sub1= dictionary with the names of the first subfolder level
    # sub2= dictionary with the names of the second subfolder level
    # sub3= dictionary with the names of the second subfolder level
    # pic_subf_xrays= in which local subfolder of the main data set are the xrays
    # pic_subf_masks= in which local subfolder of the main data set are the masks
    # 
    # success1= bool value, whether the function completed the task successful(True)
    #
    # copywrite section: ----------------------------------------------------------------------------------------------------------
    # 
    """
    print(f"--- Starting reducing number of files in data set: {input_path} ")  
    print(" under construction!!")
    print(f" path of main data set: {input_path}")
    print(f" path of combine data set: {output_path}")
    print(f" subfolder for xrays: {pic_subf_xrays}")
    print(f" subfolder for masks: {pic_subf_masks}")
    success1= False
    from_paths= []
  
    
    from_paths.append(os.path.join(combine_data_set_path, 'Lung Segmentation Data/Lung Segmentation Data'))     #>> create all the given paths of the to combine data set
    #from_paths.append(os.path.join(combine_data_set_path, 'Infection Segmentation Data/Infection Segmentation Data'))     
    
    sub1= { 0: 'Train', 1: 'Test', 2: 'Val'}                                                                    #>> dictionary with the names of the first subfolder level
    sub2= { 0: 'COVID-19', 1: 'Non-COVID', 2: 'Normal'}                                                         #>> dictionary with the names of the second subfolder level
    sub3= { 0: 'images', 1: 'lung masks'}                                                                       #>> dictionary with the names of the second subfolder level

    interim_path= os.path.join(combine_data_set_path + '_com')                                                  #>> create an interim path under the download folder to store interim data of the data set to combine
    

    try:                                                                                                        #>> delete the complete target folder before saving the recombined data
        shutil.rmtree(interim_path)
        print(f" ✅ Successfully deleted existing folder: {interim_path}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {interim_path}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()

    for i0, path in enumerate(from_paths):                                                                      #>> for all given folder branches of the new data set                                                                      
        for name3 in sub3.values():                                                                             #>> for all subfolders in level 3
            for name2 in sub2.values():                                                                         #>> for all subfolders in level 2
                for name1 in sub1.values():                                                                     #>> for all subfolders in level 1
                    copy_p= os.path.join(path, name1, name2, name3)                                             #>> build the actual path which has to be copied
                    
                    all_files = [f for f in os.listdir(copy_p) ]                                                #>> Get all the files from copy_p folder
                    if not all_files:                                                                           #>> if no files are in the actual folder
                        print(f" ❌ No files found in '{copy_p}' ")
                        return (success1)               
                    total_files = len(all_files)                                                                #>> Calculate the number of total files in the folder

                    target_path= os.path.join(interim_path, path.split('/')[-1], name2, name3)                  #>> build the actual path which to which it has to be copied
                     
                    
                     
                    os.makedirs(target_path, exist_ok=True)                                                     #>> Create the target directory if it doesn't exist
                    num1 = total_files if howmany == 0 else howmany                                             #>> define how many files of this folder shall be copied
                    print(f"{'>'*10} copy {num1: 10.0f} files from: {copy_p}\n {' '*50}to>>>: {target_path}  ")
                    copied_files= 0
                    
                    for filename in all_files[:num1]:                                                           #>> Copy num1 files from this subfolder 
                        shutil.copy(os.path.join(copy_p, filename), target_path)
                        copied_files += 1
                    
                    if (num1 == copied_files):                                                                  #>> safety check for copy success
                        print(f" ✅ all: {num1} files successfully copied")
                        success1= True
                    else:
                        print(f" ❌ file copy went wrong! from {num1} only {copied_files} have been copied\n")
    return (success1)




def combine_covid_qu_ex(main_dataset_path, combine_data_set_path, howmany=None, pic_subf_xrays=None, pic_subf_masks=None):
    """
    # project: cov-19
    # project mentor: 
    # project team: Rita, Nizar, Stephen
    # project kick off: 2025-08-29
    # verion: 2025-08-28
    # Type: function
    # Task: this function takes the downloaded dataset from the COVID-QU-Ex Dataset and:
    # a) recombines the train, test, val subfolders back into ./data/download/raw_COVID-QU-Ex folder tree with the
    #       subfolders COVID-19, Non-COVID, Normal
    # b) then renames the folder "lung masks" into "masks"
    # c) then combines the raw data folder with the COVID-QU-Ex folder into a new folder tree with the root "raw_combined"
    # 
    # 
    # variables section: -------------------------------------------------------------------------------------------------------
    # main_dataset_path= complete folder name root of data set folder tree to be copied
    # combine_data_set_path= complete folder name root of folder tree of the data set that has to be integrated
    # howmany= number of files from each subfolder, that shall be copied, 0 means ALL !
    # pic_subf_xrays= in which local subfolder of the main data set are the xrays
    # pic_subf_masks= in which local subfolder of the main data set are the masks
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
    from_paths= []
    print(f"--- Starting combining data set:      {combine_data_set_path} ")  
    print(" under construction!!")
    print(f" path of main data set: {main_dataset_path}")
    print(f" path of combine data set: {combine_data_set_path}")
    print(f" subfolder for xrays: {pic_subf_xrays}")
    print(f" subfolder for masks: {pic_subf_masks}")

    
    from_paths.append(os.path.join(combine_data_set_path, 'Lung Segmentation Data/Lung Segmentation Data'))     #>> create all the given paths of the to combine data set
    #from_paths.append(os.path.join(combine_data_set_path, 'Infection Segmentation Data/Infection Segmentation Data'))     
    
    sub1= { 0: 'Train', 1: 'Test', 2: 'Val'}                                                                    #>> dictionary with the names of the first subfolder level
    sub2= { 0: 'COVID-19', 1: 'Non-COVID', 2: 'Normal'}                                                         #>> dictionary with the names of the second subfolder level
    sub3= { 0: 'images', 1: 'lung masks'}                                                                       #>> dictionary with the names of the second subfolder level

    interim_path= os.path.join(combine_data_set_path + '_com')                                                  #>> create an interim path under the download folder to store interim data of the data set to combine
    

    try:                                                                                                        #>> delete the complete target folder before saving the recombined data
        shutil.rmtree(interim_path)
        print(f" ✅ Successfully deleted existing folder: {interim_path}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {interim_path}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()

    for i0, path in enumerate(from_paths):                                                                      #>> for all given folder branches of the new data set                                                                      
        for name3 in sub3.values():                                                                             #>> for all subfolders in level 3
            for name2 in sub2.values():                                                                         #>> for all subfolders in level 2
                for name1 in sub1.values():                                                                     #>> for all subfolders in level 1
                    copy_p= os.path.join(path, name1, name2, name3)                                             #>> build the actual path which has to be copied
                    
                    all_files = [f for f in os.listdir(copy_p) ]                                                #>> Get all the files from copy_p folder
                    if not all_files:                                                                           #>> if no files are in the actual folder
                        print(f" ❌ No files found in '{copy_p}' ")
                        return (success1)               
                    total_files = len(all_files)                                                                #>> Calculate the number of total files in the folder

                    target_path= os.path.join(interim_path, path.split('/')[-1], name2, name3)                  #>> build the actual path which to which it has to be copied
                     
                    
                     
                    os.makedirs(target_path, exist_ok=True)                                                     #>> Create the target directory if it doesn't exist
                    num1 = total_files if howmany == 0 else howmany                                             #>> define how many files of this folder shall be copied
                    print(f"{'>'*10} copy {num1: 10.0f} files from: {copy_p}\n {' '*50}to>>>: {target_path}  ")
                    copied_files= 0
                    
                    for filename in all_files[:num1]:                                                           #>> Copy num1 files from this subfolder 
                        shutil.copy(os.path.join(copy_p, filename), target_path)
                        copied_files += 1
                    
                    if (num1 == copied_files):                                                                  #>> safety check for copy success
                        print(f" ✅ all: {num1} files successfully copied")
                        success1= True
                    else:
                        print(f" ❌ file copy went wrong! from {num1} only {copied_files} have been copied\n")
    return (success1)



  

