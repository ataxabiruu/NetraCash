import base64, csv, hashlib, io, os

import cv2
import numpy as np
import streamlit as st
from gtts import gTTS
from PIL import Image, ImageOps
from streamlit_back_camera_input import back_camera_input
from ultralytics import YOLO

st.set_page_config(page_title='NetraCash', layout='wide')

@st.cache_resource
def muat_model():
    for p in ['models/best.pt', '/content/best.pt',
              '/content/drive/MyDrive/NetraCash/yolo/netracash/weights/best.pt']:
        if os.path.exists(p):
            return YOLO(p)
    st.error('best.pt tidak ditemukan. Unggah ke folder models atau mount Google Drive.')
    st.stop()

model = muat_model()

# ---------- pra-pemrosesan ----------
def normalisasi_cahaya(bgr):
    abu = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if 90 <= abu.mean() <= 180 and abu.std() >= 40:
        return bgr                      # cahaya sudah cukup, biarkan
    l, a, b = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

def cari_kontur(bgr):
    abu = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    tepi = cv2.dilate(cv2.Canny(abu, 50, 150), np.ones((5, 5), np.uint8))
    kontur, _ = cv2.findContours(tepi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for k in sorted(kontur, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(k) < 0.10 * abu.size:
            break
        sudut = cv2.approxPolyDP(k, 0.02 * cv2.arcLength(k, True), True)
        if len(sudut) == 4 and cv2.isContourConvex(sudut):
            return sudut.reshape(4, 2).astype('float32')
    return None

def luruskan(bgr, titik):
    s, d = titik.sum(axis=1), np.diff(titik, axis=1).ravel()
    asal = np.float32([titik[s.argmin()], titik[d.argmin()],
                       titik[s.argmax()], titik[d.argmax()]])   # ka-atas, kn-atas, kn-bawah, ka-bawah
    tl, tr, br, bl = asal
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    if w < 50 or h < 50:
        return None
    tujuan = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    hasil = cv2.warpPerspective(bgr, cv2.getPerspectiveTransform(asal, tujuan), (w, h))
    p = w // 10
    return cv2.copyMakeBorder(hasil, p, p, p, p, cv2.BORDER_CONSTANT, value=(128, 128, 128))

def deteksi(bgr):
    return model.predict(bgr, conf=0.6, imgsz=416, agnostic_nms=True, verbose=False)[0]

# ---------- panduan suara ----------
def panduan(bgr, titik):
    abu = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if abu.mean() < 60:
        return 'Terlalu gelap. Nyalakan lampu atau pindah ke tempat terang.'
    if (abu > 245).mean() > 0.15:
        return 'Terlalu silau. Jauhkan dari lampu.'
    if cv2.Laplacian(abu, cv2.CV_64F).var() < 60:
        return 'Foto buram. Tahan kamera dan uang agar diam.'
    if titik is None:
        return 'Letakkan uang di tengah, di atas alas polos, lalu jauhkan kamera sedikit.'
    tinggi, lebar = abu.shape
    x, y = titik.mean(axis=0)
    if x < 0.35 * lebar:
        return 'Geser uang ke kanan.'
    if x > 0.65 * lebar:
        return 'Geser uang ke kiri.'
    if y < 0.35 * tinggi:
        return 'Geser uang mendekati badan.'
    if y > 0.65 * tinggi:
        return 'Geser uang menjauhi badan.'
    if cv2.contourArea(titik) < 0.20 * abu.size:
        return 'Dekatkan kamera.'
    return 'Balik uangnya, lalu foto lagi.'

def rupiah(n):
    return f'{n:,}'.replace(',', '.') + ' rupiah'

# ---------- tampilan ----------
NOMINAL = [1000, 2000, 5000, 10000, 20000, 50000, 100000]

st.markdown("""<style>
.stApp{background:#f7f8fc;color:#141a33}
header,footer{visibility:hidden}
.block-container{padding-top:1rem;max-width:980px}
.stApp p,.stApp label,.stApp summary{color:#141a33}
html{scroll-behavior:smooth}
.nav{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;background:#fff;
  border:1px solid #e3e7f3;border-radius:18px;padding:12px 20px}
.nav strong{font-size:1.5rem;color:#2536a8}
.nav a{color:#4a5270!important;text-decoration:none;margin-left:18px;font-weight:600}
.hero{text-align:center;padding:42px 0 20px}
.hero h1{font-size:clamp(2rem,6vw,3.2rem);color:#141a33;margin:0}
.hero p{color:#626a88!important;font-size:1.1rem}
[data-testid="stFileUploaderDropzone"],[data-testid="stCameraInput"]{background:#2536a8;border-radius:18px;padding:28px}
[data-testid="stFileUploaderDropzone"] span,[data-testid="stFileUploaderDropzone"] small,
[data-testid="stCameraInput"] label p{color:#fff}
[data-testid="stFileUploaderDropzone"] button,[data-testid="stFileUploaderDropzone"] button span{background:#fff;color:#2536a8}
.angka{text-align:center;background:#141a33;color:#c9d0ee;border-radius:18px;padding:20px}
.angka b{display:block;font-size:3rem;color:#ffc83d;line-height:1.2}
.kisi{display:grid;grid-template-columns:repeat(auto-fit,minmax(90px,1fr));gap:8px;margin:12px 0}
.kisi div{background:#fff;border:1px solid #e3e7f3;border-radius:12px;padding:8px;text-align:center;color:#626a88}
.kisi b{display:block;font-size:1.3rem;color:#141a33}
.kisi .ada{border:2px solid #2536a8}
.pesan{background:#fff3cf;border-radius:14px;padding:14px;margin-bottom:12px;font-size:1.15rem;font-weight:700}
.stButton button,.stDownloadButton button{width:100%;min-height:50px;border-radius:12px;background:#fff;
  color:#141a33;border:1px solid #c9d0e8}
.bagian{margin-top:40px}
.bagian h3{color:#141a33}
.nav{position:fixed;top:12px;left:50%;transform:translateX(-50%);width:min(960px,94%);z-index:999;
  box-shadow:0 8px 30px rgba(37,54,168,.12)}
.nav a:hover{color:#2536a8!important}
.block-container{padding-top:5.5rem!important}
.hero{background:radial-gradient(ellipse at top,#dfe6ff,transparent 70%)}
[id]{scroll-margin-top:100px}
.angka-fakta{display:flex;flex-wrap:wrap;justify-content:space-around;background:#2536a8;border-radius:18px;
  padding:18px;margin-top:48px;text-align:center}
.angka-fakta div{color:#dfe6ff}
.angka-fakta b{display:block;font-size:2rem;color:#fff}
.fitur{display:flex;flex-wrap:wrap;align-items:center;gap:40px;padding:48px 0}
.fitur:nth-of-type(even){flex-direction:row-reverse}
.fitur img{flex:1 1 260px;max-width:360px;margin:auto}
.fitur section{flex:1 1 300px}
.fitur h2{color:#141a33;font-size:1.9rem}
.fitur p{color:#626a88!important;font-size:1.08rem;line-height:1.7}
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
.stApp,.stApp p,.stApp label,.stApp button,.stApp h1,.stApp h2,.stApp h3,.stApp li,.nav,.angka,.kisi,.pesan,summary{
font-family:'Plus Jakarta Sans',sans-serif!important}
.hero h1{font-weight:800;letter-spacing:-.02em}
.fitur img{transition:transform .35s}
.fitur img:hover{transform:scale(1.07) rotate(-2deg)}
.judul{text-align:center;margin:56px 0 18px}
.judul h2{color:#141a33;font-weight:800;margin:0}
.judul p{color:#626a88!important}
.kartu-kisi{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px}
.kartu{background:#fff;border:1px solid #e3e7f3;border-radius:18px;padding:20px;transition:.25s}
.kartu:hover{transform:translateY(-8px);box-shadow:0 16px 32px rgba(37,54,168,.18);border-color:#2536a8}
.kartu i{font-style:normal;font-size:2.4rem}
.kartu b{display:block;margin:8px 0 6px;color:#141a33;font-size:1.1rem}
.kartu span{color:#626a88;line-height:1.6;display:block}
.uang{border-radius:14px;padding:22px 14px;text-align:center;color:#fff;font-weight:800;font-size:1.35rem;transition:.25s;cursor:pointer}
.uang small{display:block;font-weight:400;font-size:.85rem;opacity:0;transition:.25s}
.uang:hover,.uang:active{transform:scale(1.06) rotate(-2deg)}
.uang:hover small,.uang:active small{opacity:1}
</style>""", unsafe_allow_html=True)

sesi = st.session_state
sesi.setdefault('riwayat', [])      # daftar tiap foto: [nominal, ...]
sesi.setdefault('terakhir', None)   # sidik foto terakhir, supaya tidak dihitung dua kali
sesi.setdefault('pesan', 'Arahkan kamera ke uang, lalu jepret.')
sesi.setdefault('gambar', None)
sesi.setdefault('yakin', 0.0)
sesi.setdefault('bunyi', None)

def proses(berkas, balik=False):
    foto = ImageOps.exif_transpose(Image.open(berkas)).convert('RGB')
    if balik:
        foto = ImageOps.mirror(foto)
    asli = cv2.cvtColor(np.array(foto), cv2.COLOR_RGB2BGR)
    bgr = normalisasi_cahaya(asli)
    titik = cari_kontur(bgr)
    r = deteksi(bgr)
    if titik is not None and len(r.boxes) <= 1:
        lurus = luruskan(bgr, titik)
        if lurus is not None:
            r2 = deteksi(lurus)
            lama = float(r.boxes.conf.max()) if len(r.boxes) else 0
            if len(r2.boxes) == 1 and float(r2.boxes.conf.max()) > lama:
                r = r2
    nilai = [int(model.names[int(c)]) for c in r.boxes.cls]
    sesi.gambar = r.plot()[..., ::-1]
    sesi.yakin = float(r.boxes.conf.mean()) if nilai else 0.0
    if nilai:
        sesi.riwayat.append(nilai)
        total = sum(map(sum, sesi.riwayat))
        sesi.pesan = ', '.join(rupiah(n) for n in nilai) + f'. Total {rupiah(total)}.'
    else:
        sesi.pesan = 'Uang belum terbaca. ' + panduan(asli, titik)
    sesi.bunyi = sesi.pesan

def ulangi():
    sesi.riwayat, sesi.gambar, sesi.yakin = [], None, 0.0
    sesi.pesan = sesi.bunyi = 'Total dihapus'

def batalkan():
    if sesi.riwayat:
        sesi.riwayat.pop()
        sesi.pesan = sesi.bunyi = f'Dibatalkan. Total {rupiah(sum(map(sum, sesi.riwayat)))}.'

st.markdown("""<div class="nav"><strong>NetraCash</strong><span><a href="#hitung">Hitung</a>
<a href="#fitur">Fitur</a><a href="#cara">Cara kerja</a><a href="#nominal">Nominal</a><a href="#tentang">Tentang</a><a href="#tanya">Tanya jawab</a></span></div>
<div class="hero" id="hitung"><h1>Kenali uang Rupiah lewat suara</h1>
<p>Foto uang kertasmu, NetraCash menyebutkan nominal dan totalnya.</p></div>""", unsafe_allow_html=True)

tab_unggah, tab_kamera = st.tabs(['Unggah foto', 'Kamera'])
unggahan = tab_unggah.file_uploader('Pilih atau ambil foto uang', type=['jpg', 'jpeg', 'png', 'webp'])
with tab_kamera:
    balik = st.toggle('Balik gambar (kalau tulisan uang terlihat terbalik)')
    if balik:
        st.markdown('<style>[data-testid="stCameraInput"] video,[data-testid="stCameraInput"] img,'
                    'iframe[title*="back_camera_input"]{transform:scaleX(-1)}</style>', unsafe_allow_html=True)
    arah = st.radio('Pilih kamera', ['Depan', 'Belakang'], horizontal=True)
    if arah == 'Depan':
        jepretan = st.camera_input('Jepret uang')
    else:
        st.caption('Ketuk gambar di layar untuk menjepret.')
        jepretan = back_camera_input()
with st.expander('Pengaturan'):
    suara_aktif = st.toggle('Bacakan hasil dengan suara', value=True)

sidik_lama = sesi.setdefault('sidik', set())
for berkas in (unggahan, jepretan):
    if berkas:
        sidik = hashlib.md5(berkas.getvalue()).hexdigest()
        if sidik not in sidik_lama:
            sidik_lama.add(sidik)
            proses(berkas, balik and berkas is jepretan)

lembar = [n for foto in sesi.riwayat for n in foto]
st.markdown(f'<div class="angka">Total uang<b>Rp{sum(lembar):,}</b>{len(lembar)} lembar</div>'
            .replace(',', '.'), unsafe_allow_html=True)
kotak = ''.join(f'<div class="{"ada" if n in lembar else ""}">{n // 1000} ribu<b>{lembar.count(n)}</b></div>'
                for n in NOMINAL)
st.markdown(f'<div class="kisi">{kotak}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="pesan">{sesi.pesan}</div>', unsafe_allow_html=True)
if sesi.bunyi and suara_aktif:
    try:
        mp3 = io.BytesIO()
        gTTS(sesi.bunyi, lang='id').write_to_fp(mp3)
        st.audio(mp3.getvalue(), format='audio/mp3', autoplay=True)
    except Exception:
        st.warning('Suara gagal dibuat. Cek koneksi internet.')
a, b = st.columns(2)
a.button('Ulangi dari 0', on_click=ulangi)
b.button('Batalkan terakhir', on_click=batalkan)
if sesi.gambar is not None:
    st.image(sesi.gambar, caption=f'Hasil deteksi (keyakinan {sesi.yakin:.0%})' if sesi.yakin else 'Belum terbaca')

def gambar_svg(isi):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 240">'
           '<circle cx="160" cy="120" r="112" fill="#e4e9ff"/>' + isi + '</svg>')
    return 'data:image/svg+xml;base64,' + base64.b64encode(svg.encode()).decode()

def lembar_uang(x, y, warna, putar):
    return (f'<g transform="rotate({putar} {x+80} {y+40})"><rect x="{x}" y="{y}" width="160" height="80" rx="10" fill="{warna}"/>'
            f'<circle cx="{x+80}" cy="{y+40}" r="22" fill="#fff" opacity=".85"/>'
            f'<rect x="{x+14}" y="{y+14}" width="34" height="8" rx="4" fill="#fff"/></g>')

FITUR = [
    ('Beberapa lembar, satu foto', 'Setiap lembar yang terbaca diberi kotak, lalu nominalnya dijumlahkan. Susun uang berdampingan, jangan bertumpuk.',
     lembar_uang(50, 55, '#2536a8', -10) + lembar_uang(105, 105, '#5b72e8', 8)),
    ('Hasil dibacakan', 'Nominal dan total diucapkan dalam bahasa Indonesia. Kalau belum terbaca, ada petunjuk soal cahaya dan posisi.',
     '<path d="M80 95h35l45-38v126l-45-38H80z" fill="#2536a8"/><g fill="none" stroke="#ffc83d" stroke-width="11" stroke-linecap="round">'
     '<path d="M182 92q22 28 0 56"/><path d="M208 72q42 48 0 96"/></g>'),
    ('Foto dirapikan dulu', 'Cahaya yang kurang diperbaiki. Uang yang miring juga dicoba diluruskan kalau belum lebih dari satu lembar yang terbaca.',
     lembar_uang(80, 80, '#5b72e8', -6) + '<g fill="none" stroke="#ffc83d" stroke-width="9" stroke-linecap="round">'
     '<path d="M55 80V50h35M230 50h35v30M265 160v30h-35M90 190H55v-30"/></g>'),
]
blok = ''.join(f'<div class="fitur"><img src="{gambar_svg(g)}" alt=""><section><h2>{j}</h2><p>{t}</p></section></div>'
               for j, t, g in FITUR)
st.markdown('<div class="angka-fakta"><div><b>7</b>nominal uang kertas</div><div><b>0,987</b>mAP50 pada data uji</div>'
            '<div><b>YOLO11n</b>model ringan</div></div>', unsafe_allow_html=True)
st.markdown(f'<div id="fitur">{blok}</div>', unsafe_allow_html=True)

def judul_bagian(id_, judul, ket):
    st.markdown(f'<div class="judul" id="{id_}"><h2>{judul}</h2><p>{ket}</p></div>', unsafe_allow_html=True)

def kartu(daftar):
    html = ''.join(f'<div class="kartu"><i>{i}</i><b>{j}</b><span>{t}</span></div>' for i, j, t in daftar)
    st.markdown(f'<div class="kartu-kisi">{html}</div>', unsafe_allow_html=True)

judul_bagian('cara', 'Cara kerja', 'Empat langkah dari uang sampai suara.')
kartu([
    ('💵', '1. Siapkan uang', 'Letakkan di alas polos yang terang. Beberapa lembar boleh, asal tidak bertumpuk.'),
    ('📷', '2. Ambil foto', 'Pakai kamera depan atau belakang, atau unggah foto yang sudah ada.'),
    ('🔍', '3. Dikenali', 'Foto dirapikan, lalu model YOLO11n mencari setiap lembar dan menentukan nominalnya.'),
    ('🔊', '4. Dengarkan', 'Nominal dan total dibacakan dalam bahasa Indonesia.'),
])

judul_bagian('nominal', 'Nominal yang dikenali', 'Uang kertas emisi 2022. Arahkan kursor atau sentuh kartunya.')
UANG = [('1.000', '#6b8f4e', 'Seribu rupiah'), ('2.000', '#6f7f8f', 'Dua ribu rupiah'),
        ('5.000', '#b5762f', 'Lima ribu rupiah'), ('10.000', '#7d4f9e', 'Sepuluh ribu rupiah'),
        ('20.000', '#3f8f5a', 'Dua puluh ribu rupiah'), ('50.000', '#2f6fb3', 'Lima puluh ribu rupiah'),
        ('100.000', '#c23b52', 'Seratus ribu rupiah')]
html = ''.join(f'<div class="uang" style="background:{w}">Rp{n}<small>{t}</small></div>' for n, w, t in UANG)
st.markdown(f'<div class="kartu-kisi">{html}</div>', unsafe_allow_html=True)

judul_bagian('tentang', 'Tentang NetraCash', 'Aplikasi Computer Vision untuk membantu penyandang tunanetra mengenali uang.')
kartu([
    ('🎯', 'Tujuan', 'Membantu pengguna mengenali nominal uang kertas lewat suara saat bertransaksi.'),
    ('🧠', 'Model', 'YOLO11n yang dilatih ulang dengan 774 foto latih dan 220 foto validasi.'),
    ('📊', 'Hasil uji', 'mAP50 0,987 pada 109 foto uji dari dataset yang sama. Di kamera HP hasilnya bisa lebih rendah.'),
    ('⚠️', 'Keterbatasan', 'Bisa salah baca. Uang emisi lama belum dilatih, dan petunjuk suara belum real-time.'),
])

judul_bagian('tanya', 'Tanya jawab', 'Hal yang sering ditanyakan.')
for t, j in [
    ('Kenapa uang saya tidak terbaca?', 'Biasanya karena foto buram, gelap, uang terlipat, atau tertutup tangan.'),
    ('Apakah hasilnya selalu benar?', 'Tidak. Untuk transaksi penting, pastikan lagi nominalnya.'),
    ('Bisa beberapa lembar sekaligus?', 'Bisa, selama tidak bertumpuk.'),
    ('Apakah bisa mengecek uang palsu?', 'Tidak. NetraCash hanya mengenali nominal.'),
    ('Apakah perlu internet?', 'Ya, untuk membuka aplikasi dan membuat suara.'),
]:
    with st.expander(t):
        st.write(j)
