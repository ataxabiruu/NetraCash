"""Siapkan data dan latih YOLO11n. Jalankan di Google Colab (GPU T4).
Sebelumnya: pip install ultralytics, mount Google Drive, unggah zip dataset."""
import os, glob, json, zipfile, shutil, collections
from ultralytics import YOLO

BASE = '/content/drive/MyDrive/NetraCash'
ZIP_DET = glob.glob('/content/drive/MyDrive/**/*Rupiah*Detection*.zip', recursive=True)[0]
ASAL, YOLO_DIR = '/content/det_asal', '/content/det_yolo'
shutil.rmtree(YOLO_DIR, ignore_errors=True)
zipfile.ZipFile(ZIP_DET).extractall(ASAL)
NOMINAL = [1000, 2000, 5000, 10000, 20000, 50000, 100000]
PETA = {str(n): n for n in NOMINAL}

for bagian in ['train', 'valid', 'test']:
    d = json.load(open(f'{ASAL}/{bagian}/_annotations.coco.json'))
    nama_kelas = {c['id']: c['name'] for c in d['categories']}
    kotak = collections.defaultdict(list)
    for a in d['annotations']:
        kotak[a['image_id']].append(a)
    os.makedirs(f'{YOLO_DIR}/{bagian}/images')
    os.makedirs(f'{YOLO_DIR}/{bagian}/labels')
    jumlah = 0
    for im in d['images']:
        baris = []
        for a in kotak[im['id']]:
            nilai = PETA.get(nama_kelas[a['category_id']])
            if nilai:
                x, y, w, h = map(float, a['bbox'])
                W, H = im['width'], im['height']
                baris.append(f'{NOMINAL.index(nilai)} {(x+w/2)/W:.6f} {(y+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}')
        if not baris:
            continue
        shutil.copy(f"{ASAL}/{bagian}/{im['file_name']}", f'{YOLO_DIR}/{bagian}/images/')
        stem = os.path.splitext(im['file_name'])[0]
        open(f'{YOLO_DIR}/{bagian}/labels/{stem}.txt', 'w').write('\n'.join(baris))
        jumlah += 1
    print(bagian, jumlah, 'foto')

open(f'{YOLO_DIR}/data.yaml', 'w').write(
    f'path: {YOLO_DIR}\ntrain: train/images\nval: valid/images\ntest: test/images\n'
    f'names: {[str(n) for n in NOMINAL]}\n')

model = YOLO('yolo11n.pt')
model.train(data=f'{YOLO_DIR}/data.yaml', epochs=30, imgsz=416, batch=16, patience=8,
            degrees=180, fliplr=0.0, project=f'{BASE}/yolo', name='netracash', exist_ok=True)
hasil = YOLO(f'{BASE}/yolo/netracash/weights/best.pt').val(data=f'{YOLO_DIR}/data.yaml', split='test')
print('mAP50 data uji:', hasil.box.map50)
