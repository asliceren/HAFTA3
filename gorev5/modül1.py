# -*- coding: windows-1254 -*-
import cv2
import numpy as np

img = cv2.imread('resim.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Görüntü dosyası bulunamadı. Dosya yolunu kontrol ediniz.")

hazir_medyan = cv2.medianBlur(img, 5)

def manuel_medyan_filtre(goruntu, boyut=5):
    yukseklik, genislik = goruntu.shape
    yaricap = boyut // 2

    dolgulu_img = np.pad(goruntu, pad_width=yaricap, mode='edge')
    cikti = np.zeros((yukseklik, genislik), dtype=np.uint8)
    ortanca_indeks = (boyut * boyut) // 2

    for y in range(yukseklik):
        for x in range(genislik):
            pencere = []
            for ky in range(boyut):
                for kx in range(boyut):
                    pencere.append(int(dolgulu_img[y + ky, x + kx]))

            pencere.sort()
            cikti[y, x] = pencere[ortanca_indeks]

    return cikti

manuel_medyan = manuel_medyan_filtre(img, boyut=5)

cv2.imwrite('hazir_medyan_5x5.jpg', hazir_medyan)
cv2.imwrite('manuel_medyan_5x5.jpg', manuel_medyan)

cv2.imshow('Salt and Pepper Gurultulu Goruntu', img)
cv2.imshow('OpenCV Hazir Medyan 5x5', hazir_medyan)
cv2.imshow('Manuel Medyan 5x5', manuel_medyan)

cv2.waitKey(0)
cv2.destroyAllWindows()
