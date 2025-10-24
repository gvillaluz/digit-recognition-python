import numpy as np
import tkinter as tk
import matplotlib.pyplot as plt
from tkinter import filedialog
import keras
import cv2 as cv

model = keras.models.load_model('model.h5')

root = tk.Tk()
root.withdraw()

def display_image(image):
    plt.imshow(image, cmap = 'gray')
    plt.title('Selected Image')
    plt.axis('off')
    plt.show()
    
def detect_contours(thresh):
    detected_contours = []
    
    contours, hierarchy = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    for con in contours:
        x, y, w, h = cv.boundingRect(con)
        print(f"x={x}, y={y}, w={w}, h={h}")
        
        if w > 10 and h > 10:
            digit = thresh[y:y+h, x:x+w]
            
            digit = cv.copyMakeBorder(
                digit,
                top=30, bottom=30, left=30, right=30,
                borderType=cv.BORDER_CONSTANT,
                value=0
            )
            
            digit = cv.resize(digit, (28, 28), interpolation=cv.INTER_AREA)
            
            kernel = np.ones((2, 2), np.uint8)
            digit = cv.dilate(digit, kernel, iterations=1)

            digit = digit / 255.0
            digit = digit.reshape(1, 28, 28)
            
            detected_contours.append(digit)
    
    return detected_contours

def predict_input(images):
    prediction_images = []
    
    for img in images:
        prediction_images.append(np.argmax(model.predict(img)))
        
    return prediction_images

try: 
    file_path = filedialog.askopenfilename(
        title='Select an image', 
        filetypes=[("PNG files","*.png"),("JPEG files","*.jpg;*.jpeg")]
    )
    
    img = cv.imread(file_path, flags = cv.IMREAD_COLOR)
    img_gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    
    img_gray = cv.GaussianBlur(img_gray, (5, 5), 0)
    
    normalized_image = cv.normalize(img_gray, None, 0, 255, cv.NORM_MINMAX)
    
    threshold, thresh = cv.threshold(normalized_image, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    
    images = detect_contours(thresh)
    
    predictions = predict_input(images)
    
    for img in images: 
        display_image(img.reshape(28, 28))
        
        
    for digit in predictions:
        print("Predicted number: ", digit)
    
except Exception as e:
    print(e)