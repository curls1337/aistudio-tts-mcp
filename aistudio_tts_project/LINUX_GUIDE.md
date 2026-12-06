# Panduan Lengkap Linux Ubuntu (Desktop & Headless Server)

Dokumentasi ini menjelaskan cara menjalankan **AI Studio TTS Automation** di **Linux Ubuntu** dengan fitur **Multi-Profile (Banyak Akun)**.

---

## 1. Persiapan Awal di Linux Ubuntu

Jalankan perintah berikut di terminal Ubuntu:
```bash
# Update repository
sudo apt update && sudo apt upgrade -y

# Install Python3, venv, dan Xvfb (Virtual Framebuffer untuk server)
sudo apt install -y python3 python3-pip python3-venv xvfb

# Install Google Chrome Stable
wget https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb
sudo dpkg -i google-chrome-stable_current_amd64.deb || sudo apt -f install -y

# Masuk ke folder project dan aktifkan virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependensi
pip install -r requirements.txt
playwright install
```

Beri izin eksekusi script bash:
```bash
chmod +x tambah_profil.sh
```

---

## 2. Cara Menambah Profil / Akun Baru di Ubuntu

### Opsi 1: Auto-Login Otomatis (Direkomendasikan - Tanpa Ketik Manual)
Cukup jalankan script:
```bash
./tambah_profil.sh
```
Pilih opsi **[1] Login Otomatis**, masukkan nama profil (misal: `akun2`), dan masukkan kredensial:
`email|password|2fa_secret`
Sistem akan otomatis membuka browser, mengetik email, password, menghitung token 2FA TOTP secara otomatis, dan menyimpan sesi ke profil tersebut!

Atau langsung lewat perintah CLI:
```bash
python3 aistudio_cli.py --login-account "user@gmail.com|pass123|sigu ncmq vcu2 kkji laxl j5pw cvq4 ugaj" --profile akun2
```

Atau batch import file:
```bash
python3 aistudio_cli.py --import-accounts accounts.txt
```

---

### Opsi 2: Login Manual di Ubuntu Desktop (Ada Layar GUI)
```bash
./tambah_profil.sh
```
Pilih opsi **[2] Login Manual**.
1. Jendela Chrome akan terbuka otomatis di layar Ubuntu Anda.
2. Login ke akun Google Anda seperti biasa.
3. Setelah selesai login, kembali ke terminal dan tekan **`[ENTER]`**.
4. Profil tersimpan di folder `profiles/akun2`!

---

### Opsi 3: Di Ubuntu Server Headless Tanpa Layar (Metode Salin Profil)
Jika server Ubuntu Anda hanya berbasis Command Line (SSH tanpa monitor):
1. Di komputer Windows Anda, jalankan file **`tambah_profil.bat`** untuk login akun (`akun2`, `akun3`, dll.).
2. Setelah login selesai, salin folder **`profiles/`** dan `profiles.json` dari Windows ke folder project di Ubuntu Server:
   ```bash
   scp -r d:\aistudio\profiles user@ip_server:/path/to/aistudio_tts/
   scp d:\aistudio\profiles.json user@ip_server:/path/to/aistudio_tts/
   ```
3. Folder sesi/cookies akan terbawa ke Ubuntu sehingga di server langsung berstatus login!

---

## 3. Melihat Daftar Profil yang Tersimpan
```bash
python3 aistudio_cli.py --list-profiles
```

---

## 4. Menjalankan dengan Fitur Auto-Rotate (Anti-Limit)

Ketika server/AI Anda memproses audio, gunakan flag `--auto-rotate`:

### Di Ubuntu Desktop:
```bash
python3 aistudio_cli.py --auto-rotate --voice "Fola" --style "Friendly" --text "Halo dari Linux Ubuntu! <laugh>" --run
```

### Di Ubuntu Server Headless (Menggunakan Xvfb):
```bash
xvfb-run -a python3 aistudio_cli.py --auto-rotate --voice "Fola" --style "Friendly" --text "Halo dari Linux Ubuntu! <laugh>" --run
```

* Jika akun aktif terkena batas kuota (*rate limit / quota exceeded*), sistem akan **otomatis menutup Chrome -> berganti ke akun berikutnya (misal akun2) -> memproses audio sampai selesai -> menyimpan file audio & JSON -> menutup browser kembali!*

---

## 5. Contoh Pemanggilan oleh Script AI / Backend Server di Ubuntu

```python
import subprocess
import json
import glob
import os

def generate_speech_auto(text: str, voice: str = "Fola", style: str = "Friendly"):
    cmd = [
        "xvfb-run", "-a", "python3", "aistudio_cli.py",
        "--auto-rotate",
        "--voice", voice,
        "--style", style,
        "--text", text,
        "--run"
    ]
    subprocess.run(cmd, check=True)

    # Ambil file JSON terbaru di outputs/
    json_files = sorted(glob.glob("outputs/*.json"), key=os.path.getmtime)
    if json_files:
        with open(json_files[-1], "r", encoding="utf-8") as f:
            return json.load(f)
    return None

# Contoh eksekusi oleh AI:
data = generate_speech_auto("<gasp> Sistem AI di Ubuntu berhasil memproses suara! <laugh>")
print("Profil Digunakan :", data["profile_used"])
print("Lokasi Audio     :", data["audio"]["filepath"])
print("Durasi           :", data["audio"]["duration"])
```
