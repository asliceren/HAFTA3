# -*- coding: windows-1254 -*-
import cv2
import numpy as np

img = cv2.imread('dusuk_kontrast - Kopya (2).jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Görüntü dosyası bulunamadı. Dosya yolunu kontrol ediniz.")

yukseklik, genislik = img.shape
toplam_piksel = yukseklik * genislik

histogram = np.zeros(256, dtype=int)

for y in range(yukseklik):
    for x in range(genislik):
        piksel_degeri = img[y, x]
        histogram[piksel_degeri] += 1

cdf = np.zeros(256, dtype=int)
cdf[0] = histogram[0]

for i in range(1, 256):
    cdf[i] = cdf[i - 1] + histogram[i]

cdf_min = 0
for i in range(256):
    if cdf[i] > 0:
        cdf_min = cdf[i]
        break

esitleme_tablosu = np.zeros(256, dtype=np.uint8)

if toplam_piksel - cdf_min > 0:
    for i in range(256):
        if cdf[i] > 0:
            yeni_deger = ((cdf[i] - cdf_min) / (toplam_piksel - cdf_min)) * 255.0
            esitleme_tablosu[i] = int(round(yeni_deger))
else:
    esitleme_tablosu[:] = img[0, 0]

esitlenmis_img = np.zeros((yukseklik, genislik), dtype=np.uint8)

for y in range(yukseklik):
    for x in range(genislik):
        eski_piksel = img[y, x]
        esitlenmis_img[y, x] = esitleme_tablosu[eski_piksel]

cv2.imwrite('histogram_esitlenmis.jpg', esitlenmis_img)

cv2.imshow('Orijinal Dusuk Kontrastli Goruntu', img)
cv2.imshow('Histogram Esitlenmis Goruntu', esitlenmis_img)

cv2.waitKey(0)
cv2.destroyAllWindows()
