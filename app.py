import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

# Load model đã train
model = tf.keras.models.load_model("fashion_cnn_model.h5")

# Labels
fashion_mnist_labels = {
    0: 'T-shirt/top',
    1: 'Trouser',
    2: 'Pullover',
    3: 'Dress',
    4: 'Coat',
    5: 'Sandal',
    6: 'Shirt',
    7: 'Sneaker',
    8: 'Bag',
    9: 'Ankle boot'
}

st.title("👕 Fashion MNIST - Image Classifier")
st.write("Kéo thả ảnh (quần áo, giày, túi,...) để AI dự đoán")

uploaded_file = st.file_uploader("Kéo & thả ảnh vào đây", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Mở ảnh
    image = Image.open(uploaded_file).convert('L')  # Grayscale
    st.image(image, caption='Ảnh bạn đã tải lên', use_container_width=True)

    # Resize về 28x28
    image = ImageOps.fit(image, (28,28))
    
    # Chuyển thành numpy
    img_array = np.array(image)
    img_array = img_array / 255.0     # Normalize
    img_array = img_array.reshape(1,28,28,1)

    # Dự đoán
    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction)

    # Hiển thị kết quả
    st.subheader("🔍 Kết quả dự đoán")
    st.write(f"**Loại:** {fashion_mnist_labels[predicted_class]}")
    st.write(f"**Độ tin cậy:** {confidence*100:.2f}%")

    # Hiển thị xác suất các lớp
    st.subheader("📊 Xác suất từng lớp")
    for i, label in fashion_mnist_labels.items():
        st.write(f"{label}: {prediction[0][i]*100:.2f}%")
