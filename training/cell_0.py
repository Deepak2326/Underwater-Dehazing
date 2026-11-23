# AquaClear v2: independent, reproducible experiment. Original model is preserved.
import os, json, hashlib, shutil, time
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from google.colab import drive
drive.mount('/content/drive')
keras.utils.set_random_seed(42)
RAW = Path('/content/drive/MyDrive/UIEB/raw')
REF = Path('/content/drive/MyDrive/UIEB/reference')
RUN = Path('/content/drive/MyDrive/UIEB/aquaclear_v2')
RUN.mkdir(parents=True, exist_ok=True)
SIZE, BATCH = 256, 8
print('TensorFlow:', tf.__version__, 'GPU:', tf.config.list_physical_devices('GPU'))
if not tf.config.list_physical_devices('GPU'):
    raise RuntimeError('Select Runtime > Change runtime type > T4 GPU before training.')