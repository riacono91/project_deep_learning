# COVID-19 X-Ray Detection Project
## Project Overview

This project implements an advanced machine learning pipeline for COVID-19 detection using chest X-ray images. The system processes and analyzes X-ray images to classify them into three categories:
- COVID-19 positive cases
- Non-COVID (including Viral Pneumonia and Lung Opacity)
- Normal cases
## Project Structure (Detailed)

```text
|- data/                                   <- Dataset organization and processing
|   |- download/                           <- Raw downloaded datasets from Kaggle
|   |   |- raw_combined/                   <- Combined datasets
|   |   |- raw_reduced/                    <- Reduced dataset for development
|   |   |- raw0/                           <- Original downloaded data
|   |- processed/                          <- Data processing pipeline stages
|   |   |- 1No_duplicates/                 <- Clean data without duplicates
|   |   |- 2No_outliers/                   <- Data after outlier removal
|   |   |- 3resized/                       <- Resized images
|   |   |- 4maskcropped/                   <- Images cropped with masks
|   |   |- 5normalized/                    <- Normalized images
|   |   |- 6split/                         <- Train/Val/Test splits
|   |   |- 7histogram/                     <- Histogram-adjusted images
|   |   |- 9npys/                          <- Numpy array format data
|   |- raw/                                <- Combined raw datasets
|- notebooks/                              <- Jupyter notebooks for analysis and training
|   |- image_size_analysis*.ipynb         <- Image size and distribution analysis
|   |- SR_pytorch_resnet50_*.ipynb        <- ResNet50 training, evaluation, and interpretability
|   |- SR_t-SNE_LDA_*.ipynb               <- t-SNE/LDA dimensionality reduction
|   |- SR_UMAP_PCA_*.ipynb                <- UMAP/PCA visualization
|   |- Pytorch_DenseNet121_Rita/          <- DenseNet121 implementation and results
|   |   |- train_densenet_121_xray_v2.py   <- DenseNet121 training script
|   |   |- post_training_analysis.py       <- DenseNet121 post-training analysis
|   |   |- densenet121_arch.png            <- DenseNet121 architecture diagram
|   |   |- Results/                        <- DenseNet121 model outputs
|   |       |- densenet121_v2.pt           <- Trained model weights
|   |       |- training_log.csv            <- Training metrics log
|- src/                                    <- Source code
|   |- data_check/                         <- Data validation and preprocessing
|   |   |- data_precheck1.py               <- Data integrity checks
|   |   |- manipulate_pics.py              <- Image processing functions
|   |   |- online_data_download.py         <- Dataset download tools
|   |- features/                           <- Feature engineering scripts
|   |   |- build_features.py               <- Feature construction
|   |- models/                             <- Model training and prediction
|   |   |- predict_model.py                <- Model prediction script
|   |   |- train_model.py                  <- Model training script
|   |- visualization/                      <- Visualization utilities
|   |   |- visualize.py                    <- Visualization scripts
|- reports/                                <- Generated analysis and visualizations
|   |- figures_data_preparation/           <- Data pipeline diagrams
|   |- figures_UMAP_t-SNE_PCA_LDA/         <- Dimensionality reduction plots
|   |- resnet50_14_224_UN/                 <- ResNet50 model results (variant 1)
|   |- resnet50_16_224_N/                  <- ResNet50 model results (variant 2)
|   |- results_resnet50_output10_256/      <- ResNet50 output analysis
|- references/                             <- Project documentation and papers
|- main_cov19.py                           <- Main pipeline execution script
```

### Detailed Components Description

#### 1. Notebooks (`/notebooks`)
The notebooks are organized by analysis type:

* **Image Analysis**
  - `image_size_analysis*.ipynb`: Statistical analysis of image dimensions and characteristics
  - Helps determine optimal preprocessing parameters

* **ResNet50 Implementation**
  - `SR_pytorch_resnet50_training.ipynb`: Base model training
  - `SR_pytorch_resnet50_training_CLR.ipynb`: Training with Cyclical Learning Rates
  - `SR_pytorch_resnet50_finest_tune.ipynb`: Model fine-tuning procedures
  - `SR_pytorch_resnet50_evaluation_F1.ipynb`: Performance evaluation with F1 metrics
  - `SR_pytorch_resnet50_shap.ipynb`: Model interpretability using SHAP values

* **Data Visualization and Analysis**
  - `SR_t-SNE_LDA_*.ipynb`: t-SNE and LDA for dimensionality reduction
  - `SR_UMAP_PCA_*.ipynb`: UMAP and PCA analysis for data visualization
  - Different versions for 2 and 3 category classification

* **Alternative Models**
  - `Pytorch_DenseNet121_Rita/`: DenseNet121 implementation
    - `train_densenet_121_xray_v2.py`: Main training script
      - Custom Dataset implementation for X-ray images
      - DenseNet121 model with PyTorch
      - Training loop with class weight balancing
      - Data augmentation pipeline
    - `post_training_analysis.py`: Performance analysis tools
      - Confusion matrix generation
      - Classification report
      - Performance visualization
      - Model interpretation
    - `densenet121_arch.png`: Network architecture diagram
    - `Results/`: Training outputs and analysis
      - `densenet121_v2.pt`: Trained model weights
      - `training_log.csv`: Training metrics history
      - `plots/`: Performance visualizations and curves

#### 2. Source Code (`/src`)
Core implementation of the data pipeline:

* **Data Validation (`/data_check`)**
  - `data_precheck1.py`: Performs data integrity checks
    - Validates image-mask pairs
    - Checks for data consistency
    - Handles duplicate detection
  - `manipulate_pics.py`: Image processing utilities
    - Resizing
    - Normalization
    - Mask cropping
    - Histogram adjustment
  - `online_data_download.py`: Dataset management
    - Downloads from Kaggle
    - Combines multiple sources
    - Organizes data structure

#### 3. Reports and Documentation (`/reports`)
Analysis outputs and visualizations:

* **Data Pipeline Documentation**
  - `/figures_data_preparation/`: Flowcharts and diagrams of the preprocessing steps
  - Documents each stage of data transformation

* **Analysis Results**
  - `/figures_UMAP_t-SNE_PCA_LDA/`: Dimensionality reduction visualizations
  - `/resnet50_*/`: Model performance reports and evaluations
    - Training curves
    - Confusion matrices
    - Performance metrics

#### 4. Main Script
`main_cov19.py`: Orchestrates the entire pipeline
- Controls data preprocessing flags
- Manages the processing sequence
- Implements the full data preparation workflow

## Data Sources and References

The project combines two major datasets for comprehensive COVID-19 detection:

1. **COVID-19 Radiography Database** (Kaggle)
   - Large-scale dataset of chest X-ray images
   - Multiple categories including COVID-19, Normal, and Lung Opacity
   - Includes segmentation masks for lung regions

2. **COVID-QU-Ex Dataset**
   - High-quality chest X-ray images
   - Manually verified cases
   - Includes lung segmentation masks

### Scientific References

This work is based on the following research papers:

1. M.E.H. Chowdhury, et al. "Can AI help in screening Viral and COVID-19 pneumonia?" 
   - Published in IEEE Access, Vol. 8, 2020
   - Pages: 132665 - 132676

2. Rahman, T., et al. "Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection using Chest X-ray Images" 
   - arXiv preprint arXiv:2012.02238 (2020)

## Data Processing Pipeline

The project implements a systematic data processing pipeline with the following stages:

1. **Data Collection and Integration**
   - Download datasets from Kaggle
   - Combine multiple data sources
   - Reorganize into unified structure

2. **Data Validation**
   - Check data coherence
   - Verify image-mask pairs
   - Validate metadata consistency

3. **Data Cleaning**
   - Remove duplicate images
   - Handle outliers
   - Standardize file formats

4. **Image Preprocessing**
   - Resize images to standard dimensions
   - Apply mask-based cropping
   - Normalize pixel values
   - Adjust histograms for consistency

5. **Data Split and Organization**
   - Split into Train/Validation/Test (80/10/10)
   - Maintain category balance
   - Organize in structured folders
    

--------

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>
