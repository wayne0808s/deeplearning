# ============================
# Name: Wayne Tinotenda Ndongwe
# Reg No.  R227547W
# Project: House Price Prediction with Multiple CNN Models
# ============================

# -----------------------------
# STEP 1: Import Libraries & Setup
# -----------------------------
import os
import time
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import matplotlib.pyplot as plt
from tqdm import tqdm

# Configure computing device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# Set random seeds for reproducibility
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.cuda.manual_seed_all(42)

torch.manual_seed(42)
np.random.seed(42)

# -----------------------------
# STEP 2: Load Dataset & Images - UPDATED PATHS
# -----------------------------
# Load property data from CSV - UPDATE THIS PATH
data_file = r"C:\Users\obiem\Desktop\deeplearning.images.zip\property_data.csv"  
print(f"Loading data from: {data_file}")
property_data = pd.read_csv(data_file)
print(f"Loaded {len(property_data)} property records")

# Set image directory - UPDATE THIS PATH
image_dir = Path(r"C:\Users\obiem\Desktop\deeplearning.images.zip\images")  
print(f"Image directory: {image_dir}")

# Identify image filename column
image_column_candidates = ['image_filenames', 'image_filename', 'image_path', 'filename', 'image', 'images']
selected_image_col = None
for col in property_data.columns:
    if col.lower() in [c.lower() for c in image_column_candidates]:
        selected_image_col = col
        break

if selected_image_col is None:
    # Fallback: look for any column with 'image' or 'photo'
    for col in property_data.columns:
        if 'image' in col.lower() or 'photo' in col.lower():
            selected_image_col = col
            break

if selected_image_col is None:
    # If still not found, check all columns for image-related content
    print("Available columns in dataset:")
    for col in property_data.columns:
        print(f"  - {col}")
    raise KeyError("Could not find image column in dataset")
print(f"Using image column: {selected_image_col}")

def find_image_file(cell_value):
    """Locate image file from cell value"""
    if pd.isna(cell_value):
        return None
    
    if isinstance(cell_value, str):
        # Handle multiple filenames separated by | or ;
        if '|' in cell_value:
            filename = cell_value.split('|')[0].strip()
        elif ';' in cell_value:
            filename = cell_value.split(';')[0].strip()
        else:
            filename = cell_value.strip()
    else:
        filename = str(cell_value)
    
    # Check if absolute path exists
    file_path = Path(filename)
    if file_path.exists():
        return file_path
    
    # Try relative to image directory
    relative_path = image_dir / filename
    if relative_path.exists():
        return relative_path
    
    # Try with common extensions
    for extension in ['.jpg', '.jpeg', '.png', '.webp', '.bmp']:
        test_path = image_dir / (filename + extension)
        if test_path.exists():
            return test_path
    
    # Try without extension if filename has one
    if '.' in filename:
        name_only = filename.split('.')[0]
        for extension in ['.jpg', '.jpeg', '.png', '.webp', '.bmp']:
            test_path = image_dir / (name_only + extension)
            if test_path.exists():
                return test_path
    
    return None

# Create image path column
property_data['image_path'] = property_data[selected_image_col].apply(find_image_file)
valid_image_count = property_data['image_path'].notna().sum()
print(f"Found {valid_image_count} valid images out of {len(property_data)} records")

# Show sample of found images
if valid_image_count > 0:
    sample_images = property_data[property_data['image_path'].notna()]['image_path'].head(3)
    print("Sample image paths found:")
    for img_path in sample_images:
        print(f"  - {img_path}")

# Identify price column
price_column = None
for col in property_data.columns:
    if any(keyword in col.lower() for keyword in ['price', 'value', 'listing']):
        price_column = col
        break

if price_column is None:
    print("Available columns for price detection:")
    for col in property_data.columns:
        print(f"  - {col}")
    raise KeyError("Could not find price column")
print(f"Using price column: {price_column}")

# Clean price data
property_data[price_column] = pd.to_numeric(property_data[price_column], errors='coerce')
initial_count = len(property_data)
property_data = property_data[property_data[price_column].notna()].reset_index(drop=True)
removed_count = initial_count - len(property_data)
print(f"Removed {removed_count} records with invalid prices")
print(f"Records after cleaning: {len(property_data)}")

# Show basic statistics about prices
if len(property_data) > 0:
    print(f"Price statistics: Min=${property_data[price_column].min():.2f}, "
          f"Max=${property_data[price_column].max():.2f}, "
          f"Mean=${property_data[price_column].mean():.2f}")

# Initialize price normalizer
price_scaler = StandardScaler()
price_scaler.fit(property_data[[price_column]].values)
print("Price normalizer ready")

# Continue with the rest of the code (Steps 3-9 remain the same)...
# [The rest of your code from STEP 3 onwards remains unchanged]