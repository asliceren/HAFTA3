# -*- coding: windows-1254 -*-
import cv2
import numpy as np

# 1. Tek kanallı (gri tonlamalı) olarak görüntüyü aç
img = cv2.imread('dusuk_kontrast.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Görüntü dosyası bulunamadı. Dosya yolunu kontrol ediniz.")

# 2. Görüntüdeki minimum ve maksimum piksel değerlerini bul
min_val = np.min(img)
max_val = np.max(img)

print(f"Orijinal Minimum Değer: {min_val}")
print(f"Orijinal Maksimum Değer: {max_val}")

# 3. [0, 255] aralığına doğrusal ölçekleme (Kontrast Germe)
# Taşma (overflow) ve tam sayı bölmesi hatalarını önlemek için float32'ye çeviriyoruz
img_float = img.astype(np.float32)

# Tüm piksellerin aynı değerde olması (sıfıra bölünme) durumunu kontrol et
if max_val - min_val > 0:
    scaled_img = ((img_float - min_val) / (max_val - min_val)) * 255.0
else:
    scaled_img = np.zeros_like(img_float)

# Değerleri yuvarlayıp tekrar 8-bit tam sayı (uint8) formatına dönüştür
scaled_img = np.round(scaled_img).astype(np.uint8)

print(f"Yeni Minimum Değer: {np.min(scaled_img)}")
print(f"Yeni Maksimum Değer: {np.max(scaled_img)}")

# 4. Sonucu kaydet ve ekranda göster
cv2.imwrite('yuksek_kontrast.jpg', scaled_img)
cv2.imshow('Orijinal Goruntu', img)
cv2.imshow('Olceklenmis Goruntu', scaled_img)

cv2.waitKey(0)
cv2.destroyAllWindows()
