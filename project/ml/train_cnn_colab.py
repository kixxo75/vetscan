"""
RUN THIS IN GOOGLE COLAB (free GPU), not in the project sandbox — TensorFlow
isn't available offline here. This trains the real CNN + Grad-CAM version of
the image branch described in the methodology, replacing the classical-CV
Random Forest stand-in used in models/image_model.json.

Steps:
1. Open a new Colab notebook, enable GPU (Runtime > Change runtime type > T4 GPU).
2. Upload data/images/ (or re-upload the 4 Kaggle zips and unzip there).
3. Paste this script in a cell and run.
4. Download the exported model and convert it for the Node.js server:
     !pip install tensorflowjs
     !tensorflowjs_converter --input_format=keras cnn_model.h5 tfjs_model/
5. Copy tfjs_model/ into this project's models/ folder, and swap server/features.js +
   server/model.js's image path for a tfjs-node inference call instead of the RF JSON.
"""
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (128, 128)
BATCH = 32
DATA_DIR = "data/images"  # expects subfolders per class, healthy/lumpy_a/lumpy_b/foot_and_mouth merged first

# Merge folders into class-named dirs before running (healthy_a+healthy_b -> healthy, etc.)
# e.g. using shutil, or just point ImageDataGenerator at a pre-merged directory.

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2,
                              rotation_range=15, zoom_range=0.15, horizontal_flip=True)

train_gen = datagen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH,
                                         subset="training", class_mode="categorical")
val_gen = datagen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH,
                                       subset="validation", class_mode="categorical")

base = tf.keras.applications.MobileNetV2(input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
base.trainable = False

model = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(train_gen.num_classes, activation="softmax"),
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

history = model.fit(train_gen, validation_data=val_gen, epochs=15)

model.save("cnn_model.h5")
print("Class indices:", train_gen.class_indices)

# --- Grad-CAM (for the explainability panel the methodology calls for) ---
# See https://keras.io/examples/vision/grad_cam/ for the full recipe once
# the base model above is trained; it hooks the last conv layer of MobileNetV2
# ("Conv_1") and overlays the activation heatmap on the input image.
