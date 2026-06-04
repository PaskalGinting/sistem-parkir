import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# load model
model = load_model("parking_model.h5")

# path gambar test
img_path = "test.png"

# load gambar
img = image.load_img(img_path, target_size=(224, 224))

# ubah ke array
img_array = image.img_to_array(img)

# normalisasi
img_array = img_array / 255.0

# tambah dimensi
img_array = np.expand_dims(img_array, axis=0)

# prediksi
prediction = model.predict(img_array)

print(prediction)

if prediction[0][0] > 0.5:
    print("Occupied")
else:
    print("Empty")