#-------------------------------------------------------------------------
# AUTHOR: your name
# FILENAME: cnn.py
# SPECIFICATION: Train a CNN using TensorFlow/Keras to classify 32x32
#                handwritten digit images (0-9)
# FOR: CS 4210 - Assignment #4
# TIME SPENT: --
#-------------------------------------------------------------------------

import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models

# Function to load dataset
def load_digit_images_from_folder(folder_path, image_size=(32, 32)):
    X = []
    y = []
    for filename in os.listdir(folder_path):
        # Getting the label from the first character of the filename
        # e.g., "3_img001.png" -> label = 3
        label = int(filename[0])

        # Converting image to grayscale and resizing to 32x32
        img = Image.open(os.path.join(folder_path, filename)).convert('L').resize(image_size)

        # Adding to feature matrix and label vector
        X.append(np.array(img))
        y.append(label)

    return np.array(X), np.array(y)

# Set paths to training and test image folders
train_path = os.path.join("images", "train")
test_path  = os.path.join("images", "test")

# Load images using the helper function
X_train, Y_train = load_digit_images_from_folder(train_path)
X_test,  Y_test  = load_digit_images_from_folder(test_path)

# Normalize pixel values from [0, 255] to [0, 1]
X_train = X_train / 255.0
X_test  = X_test  / 255.0

# Reshape to include channel dimension: (num_images, 32, 32, 1)
X_train = X_train.reshape(-1, 32, 32, 1)
X_test  = X_test.reshape(-1, 32, 32, 1)

# Build the CNN model
model = models.Sequential([

    # Convolutional layer: 32 filters, 3x3 kernel, ReLU, input shape 32x32x1
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 1)),

    # Max pooling layer: 2x2 pool size
    layers.MaxPooling2D(pool_size=(2, 2)),

    # Flatten feature maps into a 1D vector
    layers.Flatten(),

    # Fully connected layer: 64 neurons, ReLU
    layers.Dense(64, activation='relu'),

    # Output layer: 10 neurons (digits 0-9), softmax
    layers.Dense(10, activation='softmax')
])

# Compile the model
model.compile(
    optimizer='sgd',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train the model
model.fit(
    X_train, Y_train,
    batch_size=32,
    epochs=10,
    validation_data=(X_test, Y_test)
)

# Evaluate on test set
loss, acc = model.evaluate(X_test, Y_test)

# Print test accuracy
print(f"Test Accuracy: {acc:.4f}")
