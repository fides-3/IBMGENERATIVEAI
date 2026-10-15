import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from keras.models import load_model

# Load your trained model
model = load_model("classification_model.keras")

# Load a new handwritten digit image
image = Image.open("digit.jpeg")

# Convert image to grayscale
image = image.convert("L")

# Resize image to 28x28 pixels
image = image.resize((28, 28))

# Invert if the image has dark writing on white paper
image = ImageOps.invert(image)

# Convert image to NumPy array
image_array = np.array(image)

# Display the image
plt.imshow(image_array, cmap="gray")
plt.title("Image being predicted")
plt.show()

# Normalize pixel values to range 0-1
image_array = image_array.astype("float32") / 255.0

# Flatten image to 784 pixels
image_array = image_array.reshape(1, 784)

# Predict the digit
prediction = model.predict(image_array)

# Get the digit with the highest probability
predicted_digit = np.argmax(prediction)

print("Predicted digit:", predicted_digit)