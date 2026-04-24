import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import pathlib 

from tensorflow import keras
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.utils import to_categorical

# Load dataset
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

num_class = 10

# Normalize
X_train = X_train.astype('float32') / 255
X_test = X_test.astype('float32') / 255

print("shape of X_train:", X_train.shape)
print("shape of X_test:", X_test.shape)

# Reshape
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

print("shape of X_train after:", X_train.shape)
print("shape of X_test after:", X_test.shape)

# One-hot encoding
y_train = to_categorical(y_train, num_class)
y_test = to_categorical(y_test, num_class)

# Model
model = keras.Sequential([
    keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    keras.layers.MaxPooling2D((2, 2)),

    keras.layers.Conv2D(64, (3, 3), activation='relu'),
    keras.layers.MaxPooling2D((2, 2)),

    keras.layers.Flatten(),
    keras.layers.Dropout(0.5),

    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(num_class, activation='softmax')
])

model.summary()

# Compile
model.compile(loss="categorical_crossentropy", optimizer='adam', metrics=["accuracy"])

# Train
model.fit(X_train, y_train, batch_size=128, epochs=1)

# Evaluate
score = model.evaluate(X_test, y_test)
print("Accuracy on test data:", score[1])

# Save model
model.save('/home/saad/Desktop/model.keras')

# FIX: use "model" instead of baseline_model
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Save TFLite model
tflite_models_dir = pathlib.Path("./")
tflite_models_dir.mkdir(exist_ok=True, parents=True)

tflite_model_file = tflite_models_dir / 'model.tflite'
tflite_model_file.write_bytes(tflite_model)

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path='model.tflite')
interpreter.allocate_tensors()

input_index = interpreter.get_input_details()[0]["index"]
output_index = interpreter.get_output_details()[0]["index"]

# Prediction
pred_list = []

for images in X_test:
    input_data = np.array(images, dtype=np.float32)
    input_data = input_data.reshape(1, 28, 28, 1)

    interpreter.set_tensor(input_index, input_data)
    interpreter.invoke()

    prediction = interpreter.get_tensor(output_index)
    prediction = np.argmax(prediction)

    pred_list.append(prediction)

# Accuracy
accurate_count = 0
for i in range(len(pred_list)):
    if pred_list[i] == np.argmax(y_test[i]):
        accurate_count += 1

accuracy = accurate_count / len(pred_list)

print("\nAccuracy TFLite =", accuracy)

import cv2 as cv

img = cv.imread("/home/saad/Desktop/tinyML/test_img.png")

img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

img = cv.resize(img, (28, 28), interpolation=cv.INTER_AREA)

img = img.astype("float32") / 255.0

img = img.reshape(1, 28, 28, 1)

interpreter.set_tensor(input_index, img)

interpreter.invoke()

prediction = interpreter.get_tensor(output_index)
predicted_class = np.argmax(prediction)

print("Predicted class:", predicted_class)