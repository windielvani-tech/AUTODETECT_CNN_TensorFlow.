# train.py
import tensorflow as tf
from tensorflow.keras import layers, models
import os

# Lokasi dataset
data_dir = "dataset"

# Parameter
img_height = 180
img_width = 180
batch_size = 8  # kecil karena dataset kecil

# Muat dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

# Dapatkan nama kelas
class_names = train_ds.class_names
print("Kelas:", class_names)



# Normalisasi data (0-255 → 0-1)
normalization_layer = layers.Rescaling(1./255)

# Terapkan normalisasi ke dataset
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# Bangun model CNN sederhana
model = models.Sequential([
    layers.Conv2D(16, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(len(class_names))  # output sesuai jumlah kelas
])

# Compile model
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# Tampilkan arsitektur model
model.summary()



# Latih model
epochs = 10
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)

# Simpan model
model.save("model_mobil.h5")
print("Model disimpan sebagai 'model_mobil.h5'")