# -*- coding: windows-1254 -*-
import cv2
import numpy as np

img = cv2.imread('resim.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Görüntü dosyası bulunamadı. Dosya yolunu kontrol ediniz.")

yukseklik, genislik = img.shape

filtre = np.ones((3, 3), dtype=np.float32) / 9.0

dolgulu_img = np.zeros((yukseklik + 2, genislik + 2), dtype=np.float32)
dolgulu_img[1:yukseklik + 1, 1:genislik + 1] = img.astype(np.float32)

cikti = np.zeros((yukseklik, genislik), dtype=np.uint8)

for y in range(yukseklik):
    for x in range(genislik):
        bolge = dolgulu_img[y:y + 3, x:x + 3]
        toplam = 0.0
        for ky in range(3):
            for kx in range(3):
                toplam += bolge[ky, kx] * filtre[ky, kx]
        cikti[y, x] = int(round(toplam))

cv2.imwrite('gurultu_giderilmis_resim.jpg', cikti)

cv2.imshow('Gurultulu Orijinal Goruntu', img)
cv2.imshow('3x3 Ortalama Filtresi Sonucu', cikti)

cv2.waitKey(0)
cv2.destroyAllWindows()
