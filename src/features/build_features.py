# Gemini: Feature building is about transforming the raw data into a new, more meaningful representation that a model can use to learn patterns. 
# You're creating new information, not just modifying the old.
# For your project, the best example of this is the lung segmentation model you're planning. 
# The raw input is an X-ray image (a grid of pixels). The output of the segmentation model is a new "mask" image that clearly highlights the lung area. 
# This mask is a new, incredibly valuable feature Instead of trying to figure out what's important in the noisy, full-body X-ray, your second 
# classification model can now focus only on the refined, "feature-rich" image of the lungs. This makes the classification task significantly easier and more accurate
#
# Cropping as Feature Extraction
# When you use cropping as a feature extraction technique, the goal is to systematically remove irrelevant information to isolate the most important 
# part of the image. This is a deliberate, non-random step. 
# Purpose: To create a new, refined dataset that only contains the most valuable information for the model's task. In your project, you're planning
# to use a segmentation model to create masks that highlight the lungs. The process of using this mask to remove everything but the lung area is essentially 
# a form of feature extraction through cropping. You are explicitly telling the model: "Ignore everything outside of this specific region."
"""
# project: cov-19
# project mentor: 
# project team: Rita, Nizar, Stephen
# project kick off: 2025-08-11
# verion: 2025-08-22 
# Type: function
# Task: this file is a collection of functions setup, train and optimize the models for this project 
# 
#
# variables section: -------------------------------------------------------------------------------------------------------
#
#
# remark section: ----------------------------------------------------------------------------------------------------------
#
"""
import numpy as np
import pandas as pd
import os                                                                       #>> lib to interact with the OP-system, creating directories, listing files etc
import cv2                                                                      #>> lib Reading/writing images, resizing, handling images as NumPy arrays
import hashlib                                                                  #>> creating unique fingerprints of files
import random                                                                   #>> for shuffling the data
import shutil                                                                   #>> lib for higher-level file operations, copying and deleting entire directories etc


def xxxxxx(yyyyyyyy):
    """
    # Description
    #
    # input vaiables
    # xxxx= 
    #
    #
    # success1= bool value, whether the function completed the task successful(True)
    #
    # returns: success1 and ......
    """
    success1= False
    
        print("✅ blabla passed! ")
        success1= True
    return(success1, .....)



