import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
import os

# ===============================
# LOAD 3 IMAGE (pencahayaan berbeda)
# ===============================
def load_images():
    files = ["terang.jpeg", "normal.jpeg", "gelap.jpeg"]
    images = []

    for f in files:
        if os.path.exists(f):
            img = cv2.imread(f)
            images.append(img)
        else:
            print(f"{f} tidak ditemukan")

    return images


# ===============================
# KONVERSI MODEL WARNA
# ===============================
def convert_color_spaces(img):

    start = time.time()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    end = time.time()

    print("Waktu konversi:", round(end-start,4),"detik")

    return gray, hsv, lab


# ===============================
# KUANTISASI UNIFORM
# ===============================
def uniform_quantization(img, levels=16):

    step = 256 // levels
    quantized = (img // step) * step

    return quantized


# ===============================
# KUANTISASI NON UNIFORM
# menggunakan k-means clustering
# ===============================
def non_uniform_quantization(img, k=16):

    Z = img.reshape((-1,1))
    Z = np.float32(Z)

    criteria = (cv2.TERM_CRITERIA_EPS +
                cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)

    ret,label,center = cv2.kmeans(Z,k,None,criteria,10,
                                  cv2.KMEANS_RANDOM_CENTERS)

    center = np.uint8(center)
    result = center[label.flatten()]
    result = result.reshape(img.shape)

    return result


# ===============================
# ANALISIS MEMORI
# ===============================
def memory_size(img):

    bytes_size = img.size * img.itemsize
    kb = bytes_size/1024
    mb = kb/1024

    return bytes_size, kb, mb


# ===============================
# HISTOGRAM
# ===============================
def show_histogram(img, title):

    plt.figure()
    plt.hist(img.ravel(), bins=256, range=(0,256))
    plt.title(title)
    plt.xlabel("Intensitas")
    plt.ylabel("Frekuensi")
    plt.show()


# ===============================
# TAMPILKAN MATRIKS DAN VEKTOR
# ===============================
def show_matrix_vector(img):

    print("\nMatriks 5x5 pixel pertama")
    print(img[:5,:5])

    print("\nVector (flatten)")
    print(img.flatten()[:25])


# ===============================
# PROGRAM UTAMA
# ===============================
images = load_images()

for i,img in enumerate(images):

    print("\n==============================")
    print("Gambar ke-",i+1)
    print("==============================")

    gray,hsv,lab = convert_color_spaces(img)

    # Kuantisasi
    uq = uniform_quantization(gray,16)
    nuq = non_uniform_quantization(gray,16)

    # Analisis memori
    before = memory_size(gray)
    after = memory_size(uq)

    print("\nUkuran sebelum:",before[1],"KB")
    print("Ukuran sesudah:",after[1],"KB")

    ratio = before[0]/after[0]
    print("Rasio kompresi:",round(ratio,2))

    # Matriks dan vektor
    show_matrix_vector(gray)

    # Histogram
    show_histogram(gray,"Histogram Asli")
    show_histogram(uq,"Histogram Uniform")
    show_histogram(nuq,"Histogram Non Uniform")

    # Visualisasi
    plt.figure(figsize=(12,8))

    plt.subplot(2,3,1)
    plt.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
    plt.title("Original")

    plt.subplot(2,3,2)
    plt.imshow(gray,cmap='gray')
    plt.title("Grayscale")

    plt.subplot(2,3,3)
    plt.imshow(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
    plt.title("HSV")

    plt.subplot(2,3,4)
    plt.imshow(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    plt.title("LAB")

    plt.subplot(2,3,5)
    plt.imshow(uq,cmap='gray')
    plt.title("Uniform Quantization")

    plt.subplot(2,3,6)
    plt.imshow(nuq,cmap='gray')
    plt.title("Non Uniform Quantization")

    plt.tight_layout()
    plt.show()

print("\nSELESAI")