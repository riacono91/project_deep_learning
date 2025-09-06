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
import os                                                                       #>> lib to interact with the OP-system, creating directories, listing files etc
import cv2                                                                      #>> lib Reading/writing images, resizing, handling images as NumPy arrays
import random                                                                   #>> for shuffling the data
import shutil                                                                   #>> lib for higher-level file operations, copying and deleting entire directories etc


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
        print(f" ❌ Resolution check failed! The follwing pictures in folder: {folder_path} have a different resolution:\n")
        #for img in inconsistent_images:
        #    print(f"  - {img}")
    else:
        print(f" ✅ Resolution check passed! All images in folder: {folder_path} have the same resolution\n")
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


def maskcrop_images(input_folder_images, input_folder_masks, output_folder, save_PNG):
    """
    # crop all images in input_folder_images with their respective masks in input_folder_masks
    # ATTENTION: from here onward the images are not visible anymore, they are just numpy arrays
    # input_folder_images= complete folder name from where to take the images from
    # input_folder_masks= complete folder name from where to take the masks from
    # output_folder= complete folder name to which the cropped images has to be copied to
    # save_PNG= boolean flag whether additionally to the created cropped numpy files the visible PNG shall be created
    # success1= bool value, whether the function completed the task successful(True)
    #
    # returns: success1
    """
    success1= False
    os.makedirs(output_folder, exist_ok=True)                                                               #>> create the output folder if it does not exist
    image_files = [f for f in os.listdir(input_folder_images) if f.endswith(('.png', '.jpg', '.jpeg'))]     #>> read contained image files
    if not image_files:                                                                                     #>> check if there are image files
        print(f" ❌ Nothing to crop! No image files found in '{input_folder_images}'")
    masks_files = [f for f in os.listdir(input_folder_masks) if f.endswith(('.png', '.jpg', '.jpeg'))]      #>> read contained image files
    if not masks_files:                                                                                     #>> check if there are masks files
        print(f" ❌ Nothing to crop! No masks files found in '{input_folder_masks}'")
    if not len(image_files) == len(masks_files):                                                            #>> check if smae number of images and masks
        print(f" ❌ The number of image and masks files differ! Images: {len(image_files)}    Masks: {len(masks_files)}")
    # if not os.path.exists(mask_path):
    if (not len(image_files) == len(masks_files)) and not image_files and not masks_files:
        success1= False
        return(success1)

    print(f"--- start mask cropping images from: '{input_folder_images}' to >>> {output_folder}")
    for filename in image_files:                                                                            #>> for all files in folder
        image_path = os.path.join(input_folder_images, filename)                                            #>> construct the complete image input path
        mask_path= os.path.join(input_folder_masks, filename)                                               #>> construct the complete mask input path
        #output_path = os.path.join(output_folder, filename)                                                 #>> construct the complete image output path

        try:
            xray_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)                                         #>> read the image and mask file as gray scale
            mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            masked_img = cv2.bitwise_and(xray_img, xray_img, mask=mask_img)                                 #>> combine the image with its mask

            coords = cv2.findNonZero(mask_img)                                                              #>> Find the bounding line of the lung region
            x, y, w, h = cv2.boundingRect(coords)                                                           #>> create the smallest possible enclosing box for this bounding line            
            
            cropped_img = masked_img[y:y+h, x:x+w]                                                          #>> Crop the image and keep inside the box ONLY

            output_filepath = os.path.join(output_folder, filename.split('.')[0] + '.npy')                  #>> construct the complete image output path
            np.save(output_filepath, cropped_img)                                                           #>> Save the cropped image as a NumPy array

            if save_PNG:                                                                                    #>> if the visible PNG shall be stored as well
                output_png_filepath = os.path.join(output_folder, filename.split('.')[0] + '.png')
                cv2.imwrite(output_png_filepath, cropped_img)
            
            success1= True            
        except Exception as e:
            success1= False
            print(f" ❌ Error mask cropping the image {filename}: {e}")
            success1= False
            exit()
    print(" ✅ cropping with masks complete")
    return(success1)


def normalize_images(input_folder, output_folder, ext_normalized, save_PNG):
    """
    # Normalizes the pixel values of images in a folder to a range of 0 to 1
    # ATTENTION: from here onward the images are not visible anymore, they are just numpy arrays
    # input_folder= complete folder name from where to copy the data from
    # output_folder= complete folder name to which the data has to be copied
    # ext_normalized= string with the extension, that all normalized PNGs shall get
    # save_PNG= boolean flag whether additionally to the created numpy files the visible PNG shall be created
    # success1= bool value, whether the function completed the task successful(True)
    #
    # returns: the success1 bool flag True if everything worked fine
    """
    success1= False
    os.makedirs(output_folder, exist_ok=True)
    files = [f for f in os.listdir(input_folder) if f.endswith(('.npy'))]
    if not files:
        print(f" ❌ Nothing to normalize! No image files found in '{input_folder}'")
        success1= False
        return(success1)

    print(f"--- start normalizing images from: '{input_folder}' to >>> {output_folder}")
    for filename in files:
        try:
            input_path = os.path.join(input_folder, filename)                   #>> construct the input file path
            img = np.load(input_path)                                           #>> read the NUMPY ARRAY after masksplit_images !!!            
            normalized_img = img.astype(np.float32) / 255.0                     #>> Convert to float and normalize by dividing by the max pixel value (255 for 8-bit images)
            base_filename= filename.split('.')[0]                               #>> extract the base name without any extensionm
            output_npy_path = os.path.join(output_folder, f"{base_filename}.npy")    #>> construct the output numpy file name WITH complete path
            np.save(output_npy_path, normalized_img)                            #>> Save the former picture as a normalized NumPy array

            if save_PNG:                                                        #>> if the normalized image shall be additionally saved as PNG
                output_png_filepath = os.path.join(output_folder, f"{base_filename}{ext_normalized}.png")     #>> construct the output PNG file name WITH complete path
                PNG_to_save= (normalized_img * 255).astype(np.uint8)            #>> convert the normalized np array BACK to visible PNG
                cv2.imwrite(output_png_filepath, PNG_to_save)                   #>> Save the normalized image back to PNG for visual control
            success1= True            
        except Exception as e:
            success1= False
            print(f" ❌ Error normalizing image {filename}: {e}")
            exit()
    print(" ✅ Normalization complete.")
    return(success1)


def split_data(input_folder, output_folder, split_factor, category, ext_normalized, sub1, save_PNG):
    """
    # this function takes all the numpy array files from input_folder splits them into training, validation and testing subfolders
    # according to the factor "splitfactor"
    # input_folder= complete xray folder name from where to copy the data from
    # output_folder= complete masks folder name from where to copy the data from
    # split_factor= 3 dictionary with the splitfactors for train, validata and test data
    # category= string with the category name that is splitted
    # ext_normalized= string with the extension, that all normalized PNGs shall get
    # sub1= dictionary with the names of the subfolder names for data split
    # save_PNG= boolean flag whether additionally to the created cropped numpy files the visible PNG shall be created
    # 
    # success1= bool value, whether the function completed the task successful(True) 
    #
    # returns: success1
    """
    success1= False
    all_files = [f for f in os.listdir(input_folder) if f.endswith('.npy')]                                         #>> Get all the .npy files from the xray input_folder
    if not all_files:
        print(f" ❌ No .npy files found in '{input_folder}' Skipping data split")
        return (success1)

    print(f"--- Starting data split operation for:      {len(all_files)} files")
    random.seed(42)                                                                                                 #>> set the base value for randomization 
    random.shuffle(all_files)                                                                                       #>> Shuffle the files to ensure a random distribution    
    
    total_files = len(all_files)                                                                                    #>> Calculate the number of total files for each split
    train_count = int(total_files * split_factor[sub1[0]])                                                          #>> Calculate the number of training files
    validation_count = int(total_files * split_factor[sub1[2]])                                                     #>> Calculate the number of validation files
    test_count = total_files - train_count - validation_count                                                       #>> remaining files go to the test set to avoid rounding errors  
      
    train_files = all_files[:train_count]                                                                           #>> put the first train_count files to the train data
    validation_files = all_files[train_count:(train_count + validation_count)]
    test_files = all_files[train_count + validation_count:]                                                         #>> rest goes to test data

    try:                                                                                                            #>> delete the target folder before splitting data
        shutil.rmtree(output_folder)
        print(f" ✅ Successfully deleted existing folder: {output_folder}")
    except FileNotFoundError:
        print(f" ℹ️ Folder did not exist, no deletion needed: {output_folder}")
    except OSError as e:
        print(f" ❌ Error: {e.strerror}. Could not delete folder: {e.filename}")
        exit()
    
    splits = {                                                                                                      #>> load the files of the different categories into a dictionary
        sub1[0]: train_files,
        sub1[2]: validation_files,
        sub1[1]: test_files
    }
    for splitname in splits:                                                                                        #>> for all split categories create the subfolders 
        os.makedirs(os.path.join(output_folder, splitname), exist_ok=True)
    
    print(f"--- splitting in training set: {len(train_files)} files ({split_factor[sub1[0]] * 100}%) \
        validation set: {len(validation_files)} files ({split_factor[sub1[2]] * 100}%)     \
        test set: {len(test_files)} files ({split_factor[sub1[1]] * 100}%)")
    try:        
        for splitname, filenames in splits.items():                                                                 #>> for each categroy in dictionary splits
            for filename in filenames:                                                                              #>> for each image in list filenames
                base_name= filename.split('.')[0]                                                                   #>> extract the base name without any extensionm
                npy_source= os.path.join(input_folder, filename)                                                    #>> where does the picture come from
                npy_dest= os.path.join(output_folder, splitname, filename)                                          #>> where does the picture come from
                shutil.copy(npy_source, npy_dest)                                                                   #>> Copy the file to its respective new folder

                if save_PNG:                                                                                        #>> if the npy array shall be additionally saved as PNG
                    png_filename = f"{base_name}{ext_normalized}.png"
                    png_source = os.path.join(input_folder, png_filename)                                           #>> create the png filename WITH path
                    if os.path.exists(png_source):
                        png_dest = os.path.join(output_folder, splitname, png_filename)
                        shutil.copy(png_source, png_dest)                                                           #>> copy the file from png_source to png_dest
                    else:
                        print(f" ❌ Warning: Corresponding PNG: {png_source} for:       {filename}     not found")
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
    # input_folder= complete xray folder name from where to copy the data from
    # output_folder= complete masks folder name from where to copy the data from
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
    # input_folder= complete folder name from where to copy the data from
    # output_folder= complete folder name to which the data has to be copied
    # how1= string keyword what kind of augmentation shall be performed
    # 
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


def blabla_images(input_folder, output_folder, how1):
    """
    # Create extra augmented images from the cleaned originals, to provide "more" data for model training
    # that helps to prevent overfitting
    # it takes all immages in input_folder augments them according to the value in "how1" and stores them in the new given folder output_folder
    # The value of how1 can be:
    # "rotate":     for Rotation > teaches the model to recognize the lungs and infection regardless of the patient's exact orientation
    # "flipping":   for Flipping > flipping horizontally helps the model understand that a left lung is the same as a right lung and that 
    #                               disease patterns are often symmetrical
    # "contrast":   for Changes Contrast > helps the model generalize to X-rays that may have been taken with different machine settings
    # "brightness": for Changes in Brightness > helps the model generalize to X-rays that may have been taken with different machine settings
    # "zooming":    for Zooming > teaches the model to focus on the lung area, even if it's slightly different in size or position 
    #                               from one image to the next.
    # "cropping":   for Cropping > teaches the model to focus on the lung area, even if it's slightly different in size or position 
    #                               from one image to the next
    # -------------------------------------------------------------------------------------------------------------------------------------------
    # cropping as an augmentation technique: the goal is to create slightly different versions of the original image to make your
    # model more robust. The crops are often applied randomly or with minor variations
    # -------------------------------------------------------------------------------------------------------------------------------------------
    # input_folder= complete folder name from where to copy the data from
    # output_folder= complete folder name to which the data has to be copied
    # 
    # success1= bool value, whether the function completed the task successful(True) 
    #
    # returns: success1
    """
    success1= False
    os.makedirs(output_folder, exist_ok=True)
    files = [f for f in os.listdir(input_folder) if f.endswith('.npy')]
    if not files:
        print(f"❌ No .npy files found in '{input_folder}' Skipping flip images")
        return False

    print(f"--- flip images from: '{input_folder}' to >>> {output_folder}' ")
    for filename in files:
        try:
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, f"flipped_{filename}")

            img_array = np.load(input_path)
            flipped_img = cv2.flip(img_array, 1) # 1 for horizontal flip

            np.save(output_path, flipped_img)
            success1 = True
        except Exception as e:
            success1 = False
            print(f"❌ Error flipping image {filename}: {e}")
            exit()

    if success1:
        print(" ✅ flip operation: {how1} on folder: {input_folder} complete")
    else:
        print(" ❌ Failure! flip operation: {how1} on folder: {input_folder} failed")
    return(success1)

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











