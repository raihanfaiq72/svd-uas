import csv
import os
import sys

import numpy as np
from PIL import Image, ImageOps


NAMA_FILE_FOTO = "foto.jpg"
TINGKAT_PERINGKAT = [1, 5, 10, 20, 50, 100, 200, 400]


def muat_citra(nama_berkas):
    with Image.open(nama_berkas) as gambar:
        gambar = ImageOps.exif_transpose(gambar).convert("RGBA")
        latar_putih = Image.new("RGBA", gambar.size, "white")
        citra_rgb = Image.alpha_composite(latar_putih, gambar).convert("RGB")
        return np.asarray(citra_rgb, dtype=np.float64)


def rekonstruksi_citra(dekomposisi, peringkat):
    citra_hasil = np.dstack([
        (vektor_kiri[:, :peringkat] * nilai_singular[:peringkat])
        @ vektor_kanan[:peringkat]
        for vektor_kiri, nilai_singular, vektor_kanan in dekomposisi
    ])
    return np.clip(np.rint(citra_hasil), 0, 255)


def hitung_metrik(citra_asli, citra_hasil, peringkat, dekomposisi):
    tinggi, lebar, jumlah_kanal = citra_asli.shape
    jumlah_piksel = tinggi * lebar
    galat_kuadrat = float(np.sum((citra_asli - citra_hasil) ** 2))
    energi_citra = float(np.sum(citra_asli ** 2))
    nilai_mse = galat_kuadrat / citra_asli.size
    nilai_snr_db = (
        np.inf
        if galat_kuadrat == 0
        else 10 * np.log10(energi_citra / galat_kuadrat)
    )
    nilai_psnr_db = (
        np.inf if nilai_mse == 0 else 10 * np.log10(255 ** 2 / nilai_mse)
    )
    energi_singular = sum(
        float(np.sum(nilai_singular[:peringkat] ** 2))
        for _, nilai_singular, _ in dekomposisi
    )
    energi_total = sum(
        float(np.sum(nilai_singular ** 2))
        for _, nilai_singular, _ in dekomposisi
    )
    return {
        "peringkat": peringkat,
        "rasio_kompresi": jumlah_piksel / (peringkat * (tinggi + lebar + 1)),
        "jumlah_elemen_svd": jumlah_kanal * peringkat * (tinggi + lebar + 1),
        "nilai_mse": nilai_mse,
        "nilai_snr_db": nilai_snr_db,
        "nilai_psnr_db": nilai_psnr_db,
        "energi_persen": 100 * energi_singular / energi_total,
    }


def jalankan():
    nama_foto = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.join(os.path.dirname(os.path.abspath(__file__)), NAMA_FILE_FOTO)
    )
    folder_hasil = sys.argv[2] if len(sys.argv) > 2 else "hasil_svd"
    if not os.path.isfile(nama_foto):
        sys.exit(f"File foto tidak ditemukan: {nama_foto}")

    os.makedirs(os.path.join(folder_hasil, "rekonstruksi"), exist_ok=True)
    citra_asli = muat_citra(nama_foto)
    tinggi, lebar, _ = citra_asli.shape
    peringkat_maksimum = min(tinggi, lebar)
    batas_penghematan = int((tinggi * lebar) // (tinggi + lebar + 1))

    tingkat_uji = [k for k in TINGKAT_PERINGKAT if k < peringkat_maksimum]
    peringkat_tambahan = int(0.9 * batas_penghematan)
    if peringkat_tambahan > max(tingkat_uji, default=0):
        tingkat_uji.append(peringkat_tambahan)
    tingkat_uji = sorted(set(tingkat_uji))
    semua_peringkat = tingkat_uji + [peringkat_maksimum]

    print(f"Citra {lebar} x {tinggi} piksel. Menghitung SVD ...")
    dekomposisi = [
        np.linalg.svd(citra_asli[:, :, kanal], full_matrices=False)
        for kanal in range(3)
    ]

    baris_hasil = []
    for peringkat in semua_peringkat:
        citra_hasil = rekonstruksi_citra(dekomposisi, peringkat)
        nama_hasil = os.path.join(
            folder_hasil, "rekonstruksi", f"k_{peringkat:04d}.png"
        )
        Image.fromarray(citra_hasil.astype(np.uint8)).save(nama_hasil)
        metrik = hitung_metrik(citra_asli, citra_hasil, peringkat, dekomposisi)
        baris_hasil.append(metrik)
        print(
            f"k={peringkat:5d} "
            f"CR={metrik['rasio_kompresi']:8.2f} "
            f"MSE={metrik['nilai_mse']:10.3f} "
            f"SNR={metrik['nilai_snr_db']:7.2f} dB "
            f"PSNR={metrik['nilai_psnr_db']:7.2f} dB"
        )

    nama_csv = os.path.join(folder_hasil, "hasil_svd.csv")
    with open(nama_csv, "w", newline="", encoding="utf-8") as berkas_csv:
        kolom = list(baris_hasil[0].keys())
        penulis = csv.DictWriter(berkas_csv, fieldnames=kolom)
        penulis.writeheader()
        penulis.writerows(baris_hasil)
    print(f"Hasil CSV: {nama_csv}")
    print(f"Citra rekonstruksi: {os.path.join(folder_hasil, 'rekonstruksi')}")


if __name__ == "__main__":
    jalankan()
