# Analysis of Covid-19 chest x-rays using Deep Learning
## Project Overview

This project implements an advanced machine learning pipeline for COVID-19 detection using chest X-ray images. The system processes and analyzes X-ray images to classify them into three categories:
- COVID-19 positive cases
- Non-COVID (including Viral Pneumonia and Lung Opacity)
- Normal cases

## Project Structure

This README lists the main folders and a few important subfolders or files to help you find content quickly. Full, per-folder details follow below.

```text
|- artifacts/          <- Project artifacts and experiment tracking
|   |- data_manifest.json  <- Data versioning and tracking
|   |- eda_stats.json      <- Exploratory data analysis statistics
|   |- experiments.csv     <- Experiment results tracking
|- data/
|   |- download/        <- raw downloads (raw0, raw_combined, raw_reduced)
|   |- processed/       <- staged pipeline outputs (1No_duplicates .. 9npys)
|   |- raw/             <- combined raw datasets used for experiments
|- notebooks/
|   |- Pytorch_DenseNet121_Rita/   <- DenseNet121 training & results (train_*.py, Results/)
|   |- SR_pytorch_resnet50_*       <- ResNet50 notebooks: training, tuning, evaluation
|   |- SR_t-SNE_LDA_*, SR_UMAP_PCA_*<- Classical & dimensionality-reduction analyses
|- src/
|   |- data_check/      <- data validation & image preprocessing scripts
|   |- models/          <- training/prediction utilities (train_model.py, predict_model.py)
|   |- visualization/   <- QC notebooks and visualization tools (visualize.py)
|- streamlit/          <- Interactive web application for model demonstration
|   |- Overview.py      <- Main Streamlit application entry point
|   |- data_io.py       <- Data loading and processing utilities
|   |- ui_helpers.py    <- UI components and helper functions
|   |- utils.py         <- General utility functions
|   |- pages/           <- Additional application pages
|- reports/            <- generated figures and model evaluation outputs
|- references/         <- documentation, augmentation notes, literature
|- main_cov19.py       <- pipeline orchestration script
```

---------
## Prerequisites
+ Python 3.11.x
+ Git
+ Conda (Anaconda or Miniconda)
+ (Optional) pip
+ (Optional) CUDA Toolkit for GPU acceleration (TensorFlow / PyTorch)

### Environment Setup

Each contributor exported their own environment files. Choose the configuration that matches your needs:

### Rita's Configuration
For DenseNet121 model training and Streamlit interface:

**Environment Files:**

* `environment_Rita.yml` → Conda dependencies
* `requirements_Rita.txt` → pip dependencies 

To recreate the environment:

```bash
conda env create -f environment_Rita.yml -n covid19-env
conda activate covid19-env
pip install -r requirements_Rita.txt
```

**Compatible Components:**

* `notebooks/Pytorch_DenseNet121_Rita` - DenseNet121 training and analysis
* `src/main_covid19.py` - Main pipeline script
* `src/visualization` - Data quality checks
* `streamlit` - Interactive web interface

> These files were developed and tested using this environment.
> Make sure to activate the `covid19-env` environment before running them.

### Stephen's Configuration
For ResNet50 model and classical analysis methods:

**Environment Files:**
* `conda_requirements_stephen.yml` → Conda dependencies
* `pip_requirements_stephen.txt` → pip dependencies

**Setup Commands:**
```bash
conda env create -f conda_requirements_stephen.yml -n covid19-resnet-env
conda activate covid19-resnet-env
pip install -r pip_requirements_stephen.txt
```

**Compatible Components:**
* `main_cov19.py` - Pipeline orchestration
* ResNet50 Suite (`notebook`)
* Classical Analysis (`notebook`)
* Analysis Outputs (`/reports`)

> Make sure to activate the appropriate environment before running these components.

## Setup Guide

This short guide explains how to configure and run the main pipeline (`main_cov19.py`). For environment creation and dependency installation see the "Environment Setup" section above.

1. (Optional) Install pre-commit hooks

```bash
pip install pre-commit
pre-commit install
```

2. Configure `main_cov19.py` switches

Open `main_cov19.py` and set the booleans at the top of the file to enable the pipeline sections you want to run (for example `do_data_precheck`, `resize_resolution`, `split_pics`, `augment_pics`, etc.). The script prints progress and writes outputs into `data/processed/` by default.

3. Run the main pipeline

From the repository root, run the script with the active environment.

PowerShell (Windows)
```powershell
python .\main_cov19.py
```

Bash / macOS / Linux
```bash
python ./main_cov19.py
```

Notes:
- The script uses relative paths under `data/` and `src/`. Run it from the project root directory.
- Many pipeline steps are controlled by boolean flags in the script (see step 2) — set them before running.
- `requirements_Rita.txt` contains Rita's pip list. The legacy `requirements.txt` file has been removed.

4. Run the Streamlit Application

To launch the interactive web interface:

```bash
streamlit run .\streamlit\Overview.py
```

This will start the Streamlit server and open the application in your default web browser. The application provides interactive access to model predictions and visualizations.

---

## Data Sources and References

The project combines two major datasets for comprehensive COVID-19 detection:

1. **COVID-19 Radiography Database** (Kaggle)
   - Large-scale dataset of chest X-ray images
   - Multiple categories including COVID-19, Normal, and Lung Opacity
   - Includes segmentation masks for lung regions
   - https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database

2. **COVID-QU-Ex Dataset**
   - High-quality chest X-ray images
   - Manually verified cases
   - Includes lung segmentation masks
   - https://www.kaggle.com/datasets/anasmohammedtahir/covidqu


### Scientific References

This work is based on the following research papers:

1. M.E.H. Chowdhury, et al. "Can AI help in screening Viral and COVID-19 pneumonia?" 
   - Published in IEEE Access, Vol. 8, 2020
   - Pages: 132665 - 132676

2. Rahman, T., et al. "Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection using Chest X-ray Images" 
   - arXiv preprint arXiv:2012.02238 (2020)

-----

### Detailed Components Description

#### 1. Main Script
`main_cov19.py`: Orchestrates the entire pipeline

#### 2. Source Code (`/src`)
Core implementation of the data pipeline:

* **Data Validation (`/data_check`)**
  - `data_precheck1.py`: Performs data integrity checks
  - `manipulate_pics.py`: Image processing utilities
  - `online_data_download.py`: Dataset management

#### 3. Quality control (`/src/visualization`)
Tools and notebooks used for data quality checks and visual analysis:

* `Analyze_NPY_Dataset.ipynb` - analysis of stored numpy datasets (.npy)
* `check_gray_scale.ipynb` - verifies images are grayscale and consistent
* `check_outliers_analysis.ipynb` - visual outlier detection and reporting
* `StepByStep_compare_brightnes_and_contrast_analysis.ipynb` - stepwise brightness/contrast analysis
* `npy_dataset_summary.csv`, `npy_analysis_cache.pkl` - cached summaries and analysis artifacts
* Folders with visual outputs: `histogram_comparison_brightness_and_contrast/`, `histogram_dataset_comparison/`, `outliers_graphs/`, `xray_images_comparison_brightness_and_contrast/`

#### 4. Notebooks (`/notebooks`)
The notebooks are organized by model type:

* **Densenet121 Model**
  - `Pytorch_DenseNet121_Rita/`: DenseNet121 implementation
    - `train_densenet_121_xray_v2.py`: Main training script
    - `post_training_analysis.py`: Performance analysis tools
    - `densenet121_arch.png`: Network architecture diagram
    - `Results/`: Training outputs and analysis
      - `densenet121_v2.pt`: Trained model weights
      - `training_log.csv`: Training metrics history
      - `plots/`: Performance visualizations and curves

* **ResNet50 Model**
  - `SR_pytorch_resnet50_training.ipynb`: Base model training
  - `SR_pytorch_resnet50_training_CLR.ipynb`: Training with Cyclical Learning Rates
  - `SR_pytorch_resnet50_finest_tune.ipynb`: Model fine-tuning procedures
  - `SR_pytorch_resnet50_evaluation_F1.ipynb`: Performance evaluation with F1 metrics
  - `SR_pytorch_resnet50_shap.ipynb`: Model interpretability using SHAP values

* **Classical Models**
  - `SR_t-SNE_LDA_*.ipynb`: t-SNE and LDA for dimensionality reduction
  - `SR_UMAP_PCA_*.ipynb`: UMAP and PCA analysis for data visualization

#### 5. Analysis outputs classical model and ResNet50 & Figures (`/reports`)
Analysis outputs, figures and model evaluation artifacts:

* **Data Pipeline Documentation**
  - `/figures_data_preparation/`: Flowcharts and diagrams of the preprocessing steps
  - Documents each stage of data transformation

* **Analysis Results of the Classical Models and ResNet50**
  - `/figures_UMAP_t-SNE_PCA_LDA/`: Dimensionality reduction visualizations
  - `/resnet50_*/`: Model performance reports and evaluations


#### 6. Streamlit Application (`/streamlit`)
Interactive web interface for model demonstration and results visualization:

* **Core Components**
  - `Overview.py`: Main application entry point and dashboard
  - `data_io.py`: Data loading and processing utilities
  - `ui_helpers.py`: Reusable UI components and layouts
  - `utils.py`: General utility functions
  - `pages/`: Additional application pages and features

The Streamlit app provides:
- Interactive model inference
- Result visualization
- Data exploration tools
- Performance metrics display

To run the application:
```bash
streamlit run streamlit/Overview.py
```

--------
