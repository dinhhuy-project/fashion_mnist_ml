import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

df_train = pd.read_csv("fashion-mnist_train.csv")
df_test = pd.read_csv("fashion-mnist_test.csv")

fashion_mnist_labels = {
    0: 'T-shirt_top',
    1: 'Trouser',
    2: 'Pullover',
    3: 'Dress',
    4: 'Coat',
    5: 'Sandal',
    6: 'Shirt',
    7: 'Sneaker',
    8: 'Bag',
    9: 'Ankle_boot'
}

def row_to_image(row):
    pixels = row.values.reshape(28, 28)
    return pixels.astype(np.uint8)

# Thư mục lưu ảnh
save_train_dir = "images/fashion-mnist_train_images"
save_test_dir = "images/fashion-mnist_test_images"

os.makedirs(save_train_dir, exist_ok=True)
os.makedirs(save_test_dir, exist_ok=True)

# Lưu 10 ảnh train với tên là label
for i in range(30):
    image = row_to_image(df_train.iloc[i, 1:])
    label = df_train.iloc[i, 0]
    label_name = fashion_mnist_labels[label]

    image_path = os.path.join(save_train_dir, f"{i}_{label_name}.png")
    plt.imsave(image_path, image, cmap='gray')

# Lưu 10 ảnh test với tên là label
for i in range(30):
    image = row_to_image(df_test.iloc[i, 1:])
    label = df_test.iloc[i, 0]
    label_name = fashion_mnist_labels[label]

    image_path = os.path.join(save_test_dir, f"{i}_{label_name}.png")
    plt.imsave(image_path, image, cmap='gray')

print("✅ Đã lưu ảnh 28x28 và đặt tên theo label!")
