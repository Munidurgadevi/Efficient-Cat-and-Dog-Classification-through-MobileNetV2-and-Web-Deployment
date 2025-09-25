import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from flask import Flask, render_template, request, send_from_directory

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
IMAGE_SIZE = 224  # ImageNet standard size
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Use pre-trained MobileNetV2 with ImageNet weights (includes top classification layer)
cnn_model = MobileNetV2(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3), 
                       include_top=True, 
                       weights='imagenet')

# ImageNet class indices for cats and dogs
CAT_CLASSES = [
    281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300,
    301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320,
    321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340,
    341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360,
    361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380,
    381, 382, 383, 384, 385
]

DOG_CLASSES = [
    151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170,
    171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190,
    191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210,
    211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230,
    231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250,
    251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268
]

def preprocess_image(image_path):
    """Preprocess image for ImageNet model"""
    # Read and decode image
    img = tf.io.read_file(image_path)
    img = tf.image.decode_image(img, channels=3)
    
    # Resize to ImageNet size
    img = tf.image.resize(img, [IMAGE_SIZE, IMAGE_SIZE])
    
    # Convert to numpy array and add batch dimension
    img = tf.cast(img, tf.float32)
    img = tf.expand_dims(img, axis=0)
    
    # Apply ImageNet preprocessing
    img = preprocess_input(img)
    
    return img

def classify(model, image_path):
    """Classify image as cat or dog using ImageNet predictions"""
    try:
        # Preprocess image
        img = preprocess_image(image_path)
        
        # Get predictions
        predictions = model.predict(img, verbose=0)
        
        # Get top predictions with class names
        decoded_predictions = decode_predictions(predictions, top=10)[0]
        
        # Check the top predictions directly
        cat_score = 0.0
        dog_score = 0.0
        
        for class_id, class_name, prob in decoded_predictions:
            class_name_lower = class_name.lower()
            
            # Check if the class name contains cat-related terms
            if any(cat_term in class_name_lower for cat_term in ['cat', 'kitten', 'tabby', 'siamese', 'persian', 'egyptian']):
                cat_score += prob
            
            # Check if the class name contains dog-related terms  
            elif any(dog_term in class_name_lower for dog_term in ['dog', 'puppy', 'hound', 'terrier', 'spaniel', 'retriever', 
                                                                  'bulldog', 'poodle', 'shepherd', 'collie', 'beagle', 'boxer',
                                                                  'dalmatian', 'chihuahua', 'pomeranian', 'husky', 'corgi']):
                dog_score += prob
        
        # Determine final classification
        if cat_score > dog_score:
            label = "Cat"
        elif dog_score > cat_score:
            label = "Dog" 
        else:
            # Fallback: use the single highest prediction
            top_class_id, top_class_name, top_prob = decoded_predictions[0]
            
            if any(cat_term in top_class_name.lower() for cat_term in ['cat', 'kitten', 'tabby']):
                label = "Cat"
            elif any(dog_term in top_class_name.lower() for dog_term in ['dog', 'puppy', 'hound', 'terrier', 'spaniel']):
                label = "Dog"
            else:
                # If we can't determine, make a guess based on the class index ranges
                top_class_index = np.argmax(predictions[0])
                if 281 <= top_class_index <= 385:  # Cat range in ImageNet
                    label = "Cat"
                elif 151 <= top_class_index <= 268:  # Dog range in ImageNet
                    label = "Dog"
                else:
                    label = "Unknown"
        
        # Debug info
        print(f"Top predictions: {decoded_predictions[:5]}")
        print(f"Cat score: {cat_score:.3f}, Dog score: {dog_score:.3f}")
        print(f"Final prediction: {label}")
        
        return label
        
    except Exception as e:
        print(f"Error in classification: {str(e)}")
        return "Error"

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/classify", methods=["POST", "GET"])
def upload_file():
    if request.method == "GET":
        return render_template("home.html")
    
    file = request.files.get("image")
    if not file:
        return "No file uploaded", 400
    
    # Validate file type
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
        return "Please upload an image file (PNG, JPG, JPEG, GIF, or BMP)", 400
    
    upload_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(upload_path)
    
    try:
        label = classify(cnn_model, upload_path)
        
        return render_template("classify.html", 
                             image_file_name=file.filename, 
                             label=label)
    except Exception as e:
        return f"Error processing image: {str(e)}", 500

@app.route("/classify/<filename>")
def send_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == "__main__":
    app.run(debug=True)