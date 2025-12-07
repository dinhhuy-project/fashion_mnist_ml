import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# Bước 1: Load và Chuyển đổi dữ liệu sang định dạng Numpy
df_train = pd.read_csv("fashion-mnist_train.csv")
df_test = pd.read_csv("fashion-mnist_test.csv")
# Tạo dictionary cho các labels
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

# Tách nhãn và pixels
X_train = df_train.iloc[:, 1:].values
y_train = df_train.iloc[:, 0].values

X_test = df_test.iloc[:, 1:].values
y_test = df_test.iloc[:, 0].values

# print("Train data shape:", X_train.shape)
# print("Test data shape:", X_test.shape)

# Bước 2: Chuẩn hóa dữ liệu
X_train = X_train / 255.0
X_test = X_test / 255.0

# Kiểm tra lại khoảng giá trị
# print("Giá trị min-max sau chuẩn hóa:", X_train.min(), X_train.max())

# Bước 3: Định dạng lại ảnh
# Reshape về (28, 28, 1)
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

# print("Shape mới:", X_train.shape)

# Bước 4: Chia tập huấn luyện và validation từ tập train
from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.1, random_state=42
)

# print("Train set shape:", X_train.shape)
# print("Validation set shape:", X_val.shape)
# print("Test set shape:", X_test.shape)

# Bước 5: One-hot Encoding labels
from tensorflow.keras.utils import to_categorical

y_train_enc = to_categorical(y_train, num_classes=10)
y_val_enc = to_categorical(y_val, num_classes=10)
y_test_enc = to_categorical(y_test, num_classes=10)

# print("Shape của labels sau one-hot:", y_train_enc.shape)

# print("✅ Hoàn tất tiền xử lý dữ liệu:")
# print("- X_train shape:", X_train.shape)
# print("- X_val shape:", X_val.shape)
# print("- X_test shape:", X_test.shape)
# print("- y_train_enc shape:", y_train_enc.shape)
# print("- Giá trị pixel đã chuẩn hóa trong khoảng:", X_train.min(), "-", X_train.max())

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# Xây dựng mô hình CNN
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

# Xem tóm tắt mô hình
model.summary()

# Compile mô hình
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Huấn luyện mô hình
history = model.fit(
    X_train, y_train_enc,
    epochs=10,
    batch_size=64,
    validation_data=(X_val, y_val_enc)
)

# Đánh giá độ chính xác trên tập huấn luyện
train_loss, train_acc = model.evaluate(X_train, y_train_enc, verbose=0)

# Đánh giá độ chính xác trên tập kiểm tra
test_loss, test_acc = model.evaluate(X_test, y_test_enc, verbose=0)

print("Accuracy trên tập huấn luyện: {:.2f}%".format(train_acc * 100))
print("Accuracy trên tập kiểm tra: {:.2f}%".format(test_acc * 100))

from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Dự đoán trên tập kiểm tra
y_pred = model.predict(X_test)
y_pred_labels = np.argmax(y_pred, axis=1)

# Tính confusion matrix
cm = confusion_matrix(y_test, y_pred_labels)

# Vẽ confusion matrix dạng heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, cmap='Blues', fmt='d', xticklabels=fashion_mnist_labels.values(),
            yticklabels=fashion_mnist_labels.values())
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Confusion Matrix - Fashion MNIST')
plt.show()

# In báo cáo phân loại chi tiết
print(classification_report(y_test, y_pred_labels, target_names=fashion_mnist_labels.values()))

# Biểu đồ Accuracy
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()

# Biểu đồ Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()

plt.tight_layout()
plt.show()

# # Kiểm tra nhanh dữ liệu
# # print("Testing Dataframe: ", df_train.head())
# # print("Testing Dataframe: ", df_test.head())

model.save("fashion_cnn_model.h5")



