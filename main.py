import os
import numpy as np
from tensorflow import convert_to_tensor
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array


model = load_model('./model/model.keras')

classes = ['Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy']

valid_ext = ("jpg", "jpeg", "png")

img_paths = []

for file_name in os.listdir('./dataset/test'):
    if '.' in file_name and str(file_name).rsplit('.', 1)[1].lower() in valid_ext:
        img_paths.append(os.path.join('./dataset/test', file_name))
    
X_pred = [] 

for img_path in img_paths:
    PIL_obj = load_img(img_path, target_size=(224, 224), color_mode="rgb")
    
    img = img_to_array(PIL_obj) / 255.0  
    img = img.astype("float32")
    
    X_pred.append(img)
    
X_pred = convert_to_tensor(X_pred)

Y_pred = model.predict(X_pred)
    
predicted_label = [classes[np.argmax(item)] for item in Y_pred]

predicted_probability = [round(np.max(item) * 100, 2) for item in Y_pred]

print(predicted_label)

print(predicted_probability)