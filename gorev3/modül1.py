# -*- coding: windows-1254 -*-
import cv2
import numpy as np

img = cv2.imread('dusuk_kontrast - Kopya.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Görüntü dosyası bulunamadı. Dosya yolunu kontrol ediniz.")

clahe_hazir = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
sonuc_hazir = clahe_hazir.apply(img)

def manuel_clahe(goruntu, clip_limit=2.0, grid_boyutu=(8, 8)):
    yukseklik, genislik = goruntu.shape
    grid_y, grid_x = grid_boyutu

    blok_y = yukseklik / grid_y
    blok_x = genislik / grid_x

    lut_tablolari = np.zeros((grid_y, grid_x, 256), dtype=np.uint8)

    for ty in range(grid_y):
        for tx in range(grid_x):
            y_bas = int(round(ty * blok_y))
            y_bit = int(round((ty + 1) * blok_y))
            x_bas = int(round(tx * blok_x))
            x_bit = int(round((tx + 1) * blok_x))

            blok = goruntu[y_bas:y_bit, x_bas:x_bit]
            blok_piksel_sayisi = blok.shape[0] * blok.shape[1]

            hist = np.zeros(256, dtype=int)
            for y in range(blok.shape[0]):
                for x in range(blok.shape[1]):
                    hist[blok[y, x]] += 1

            sinir = max(1, int(round(clip_limit * (blok_piksel_sayisi / 256.0))))
            tasan_toplam = 0

            for i in range(256):
                if hist[i] > sinir:
                    tasan_toplam += hist[i] - sinir
                    hist[i] = sinir

            pay = tasan_toplam // 256
            kalan = tasan_toplam % 256

            for i in range(256):
                hist[i] += pay
            for i in range(kalan):
                hist[i] += 1

            cdf = np.zeros(256, dtype=int)
            cdf[0] = hist[0]
            for i in range(1, 256):
                cdf[i] = cdf[i - 1] + hist[i]

            cdf_min = 0
            for i in range(256):
                if cdf[i] > 0:
                    cdf_min = cdf[i]
                    break

            if blok_piksel_sayisi - cdf_min > 0:
                for i in range(256):
                    if cdf[i] > 0:
                        deger = ((cdf[i] - cdf_min) / (blok_piksel_sayisi - cdf_min)) * 255.0
                        lut_tablolari[ty, tx, i] = int(round(deger))
            else:
                lut_tablolari[ty, tx, :] = blok[0, 0]

    cikti = np.zeros((yukseklik, genislik), dtype=np.uint8)

    for y in range(yukseklik):
        gy = (y + 0.5) / blok_y - 0.5
        ty1 = int(np.floor(gy))
        ty2 = ty1 + 1
        wy = gy - ty1

        if ty1 < 0:
            ty1 = 0
            ty2 = 0
            wy = 0.0
        elif ty2 >= grid_y:
            ty1 = grid_y - 1
            ty2 = grid_y - 1
            wy = 0.0

        for x in range(genislik):
            gx = (x + 0.5) / blok_x - 0.5
            tx1 = int(np.floor(gx))
            tx2 = tx1 + 1
            wx = gx - tx1

            if tx1 < 0:
                tx1 = 0
                tx2 = 0
                wx = 0.0
            elif tx2 >= grid_x:
                tx1 = grid_x - 1
                tx2 = grid_x - 1
                wx = 0.0

            p = goruntu[y, x]

            sol_ust = float(lut_tablolari[ty1, tx1, p])
            sag_ust = float(lut_tablolari[ty1, tx2, p])
            sol_alt = float(lut_tablolari[ty2, tx1, p])
            sag_alt = float(lut_tablolari[ty2, tx2, p])

            ust = sol_ust * (1.0 - wx) + sag_ust * wx
            alt = sol_alt * (1.0 - wx) + sag_alt * wx
            son_deger = ust * (1.0 - wy) + alt * wy

            cikti[y, x] = int(round(son_deger))

    return cikti

sonuc_manuel = manuel_clahe(img, clip_limit=2.0, grid_boyutu=(8, 8))

cv2.imwrite('clahe_hazir_sonuc.jpg', sonuc_hazir)
cv2.imwrite('clahe_manuel_sonuc.jpg', sonuc_manuel)

cv2.imshow('Orijinal Goruntu', img)
cv2.imshow('OpenCV Hazir CLAHE', sonuc_hazir)
cv2.imshow('Manuel CLAHE (Hazir Fonksiyonsuz)', sonuc_manuel)

cv2.waitKey(0)
cv2.destroyAllWindows()
