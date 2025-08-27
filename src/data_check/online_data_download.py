"""
# project: cov-19
# project mentor: 
# project team: Rita, Nizar, Stephen
# project kick off: 2025-08-11
# verion: 2025-08-18_1 
# Type: function
# Task: this function downloads the complete covid-19 dataset zip file from the kaggle page, uncompresses it
# and installs it at the given path
#
# variables section: -------------------------------------------------------------------------------------------------------
#
#
# remark section: ----------------------------------------------------------------------------------------------------------
# It uses the kaggle CLI method because the simple kaggle commands seem to fail
# the user who runs this function has to have a valid kaggle token in the file:  C:/Users/username/.kaggle/kaggle.json
#
#
#
"""
import subprocess
import kagglehub

def online_data_download(base_path_download, dataset_name):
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





