# AI Studio & 9route Gemini TTS MCP Server (`aistudio-tts`)

MCP Server (**FastMCP**, mendukung `stdio` dan `streamable-http`) untuk menghasilkan audio suara AI berbahasa Indonesia & Inggris yang ekspresif menggunakan **Google AI Studio TTS** (`gemini-3.8-flash-tts`, rotasi multi-akun Chrome) dengan fallback otomatis ke **9route Gemini TTS API** (`gemini-3.1-flash-tts-preview` / `2.5`), normalisasi `-15 LUFS` + mixing multi-tokoh (`scripts/audio_studio.py`), dan penyelarasan *word-level timestamps* offline memakai **Faster-Whisper** (`scripts/align_captions.py`).

> Repositori ini bersih dari data pribadi: **tanpa `skill`**, **tanpa `memory`**, tanpa profil/cookie Chrome, dan tanpa API key.

---

## Struktur Repositori

```text
aistudio-tts-mcp/
├── server.py                              # Entrypoint MCP Server (stdio & streamable-http)
├── tts_worker.py                          # Worker Playwright/CDP + fallback 9route API
├── vnc_helper.py                          # Pengelola layar noVNC (:99) untuk login manual / CAPTCHA
├── scripts/
│   ├── audio_studio.py                    # Stitch dialog multi-tokoh (-15 LUFS, FX mikrofon, ducking)
│   └── align_captions.py                  # Word-level captions via faster-whisper offline
├── aistudio_tts_project/
│   ├── aistudio_cli.py                    # CLI multi-profil standalone
│   ├── auto_login.py                      # Helper auto-login email|password|2fa_secret via noVNC
│   ├── start_gui_login.sh                 # Buka Chrome profil di noVNC (:99 -> port 6080)
│   ├── stop_gui_login.sh                  # Tutup sesi noVNC dengan flush cookie
│   ├── tambah_profil.sh                   # Wizard CLI tambah profil akun Google baru
│   ├── accounts.example.txt               # Contoh format import akun
│   └── LINUX_GUIDE.md                     # Catatan penggunaan CLI Ubuntu
├── systemd/
│   └── aistudio-tts-mcp-http.service.example  # Template service HTTP bridge untuk Agent Zero Docker
├── narrator_voice_config.example.json     # Contoh daftar suara narator default
├── .env.example                           # Template environment variable opsional
├── requirements.txt                       # Semua dependensi Python (MCP, Playwright, Whisper, Audio)
└── .gitignore
```

---

## Daftar MCP Tools

| Tool | Fungsi |
| :--- | :--- |
| `tts_generate` | Membuat 1 file `.wav` dari teks, suara, *style prompt*, dan model. |
| `tts_generate_dialogue` | Membuat audio dialog multi-tokoh (`.wav` + `_dialogue.json` + `_captions.json` Whisper). |
| `tts_list_voices` | Menampilkan daftar suara Gemini 3.8, 30 suara prebuilt Gemini, style preset, dan tag ekspresi (`<gasp>`, `<laugh>`, `<sigh>`, `<chuckle>`). |
| `tts_list_profiles` | Melihat semua profil Chrome AI Studio, profil aktif, dan status login. |
| `tts_set_active_profile` | Menentukan profil prioritas utama di `profiles.json`. |
| `tts_login_account` | Membuka sesi login akun Google AI Studio di layar noVNC `:99` (`email\|password\|2fa_secret`). Jika kena CAPTCHA/verifikasi, langsung mengembalikan link noVNC untuk Anda selesaikan manual. |
| `tts_check_profiles` | Memeriksa apakah profil Chrome masih login aktif di AI Studio. |

---

## Panduan Install Ulang dari Nol (Linux Ubuntu / Debian)

### 1. Install Paket Sistem & Google Chrome
```bash
sudo apt update && sudo apt install -y \
  git python3 python3-venv python3-pip \
  ffmpeg xvfb x11vnc novnc websockify openbox wget curl

# Install Google Chrome Stable (wajib untuk profil AI Studio)
wget -qO /tmp/chrome.deb https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb
sudo dpkg -i /tmp/chrome.deb || sudo apt -f install -y
rm -f /tmp/chrome.deb
```

### 2. Clone Repo & Buat Virtual Environment (`.venv`)
```bash
mkdir -p ~/apps && cd ~/apps
git clone https://github.com/curls1337/aistudio-tts-mcp.git
cd aistudio-tts-mcp

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/playwright install chromium
```

> **Catatan:** Pada pemakaian pertama `tts_generate_dialogue`, `faster-whisper` akan otomatis mengunduh model `"base"` ke cache HuggingFace (`~/.cache/huggingface`). Pastikan `ffmpeg` dan `ffprobe` tersedia di `$PATH`.

### 3. Siapkan Konfigurasi Opsional (`.env` & Suara Narator)
Jika memakai **9route** sebagai cadangan API TTS atau memakai domain proxy sendiri untuk **noVNC**:
```bash
cp .env.example .env
cp narrator_voice_config.example.json narrator_voice_config.json
nano .env
```
Isi `NINEROUTE_BASE_URL` dan `NINEROUTE_API_KEY` (atau biarkan `.env` kosong jika memakai `~/.hermes/.env` — `tts_worker.py` otomatis membaca keduanya).

### 4. Login Minimal 1 Profil Google AI Studio
Ada 3 cara memilih profil awal di Linux baru:

**Cara A — Via noVNC Browser (Direkomendasikan di Server Headless):**
```bash
chmod +x aistudio_tts_project/*.sh
./aistudio_tts_project/start_gui_login.sh akun1
```
Lalu buka `http://127.0.0.1:6080/vnc.html?autoconnect=true&resize=remote` di browser (atau gunakan SSH tunnel: `ssh -L 6080:127.0.0.1:6080 user@ip-server`). Login ke `aistudio.google.com`, uji klik *Run* TTS sekali agar sesi tersimpan penuh, lalu hentikan dengan:
```bash
./aistudio_tts_project/stop_gui_login.sh
```

**Cara B — Via CLI Wizard:**
```bash
./aistudio_tts_project/tambah_profil.sh
```

**Cara C — Langsung lewat Tool MCP dari AI Agent:**
Setelah MCP terhubung ke Hermes / AionUi, cukup panggil tool `tts_login_account` dengan akun format `email|password|2fa_secret`.

---

## Cara Menghubungkan ke AI Agent

### A. Hermes / AionUi (`~/.hermes/config.yaml`, Mode `stdio`)
Ganti `<USER>` dengan username Linux Anda:
```yaml
mcp_servers:
  aistudio_tts:
    command: "/home/<USER>/apps/aistudio-tts-mcp/.venv/bin/python"
    args:
      - "/home/<USER>/apps/aistudio-tts-mcp/server.py"
    timeout: 300
    connect_timeout: 30
    enabled: true
```

### B. MCP Client Standar (Antigravity / Cursor / Claude Code)
```json
{
  "mcpServers": {
    "aistudio-tts": {
      "command": "/home/<USER>/apps/aistudio-tts-mcp/.venv/bin/python",
      "args": ["/home/<USER>/apps/aistudio-tts-mcp/server.py"]
    }
  }
}
```

### C. Agent Zero Docker (Mode `streamable-http` via Systemd)
Jika **Agent Zero** berjalan di container Docker, pasang bridge HTTP di IP gateway Docker (`172.17.0.1:8789`):
```bash
mkdir -p ~/.config/systemd/user
sed "s|/home/USER|$HOME|g" systemd/aistudio-tts-mcp-http.service.example \
  > ~/.config/systemd/user/aistudio-tts-mcp-http.service

systemctl --user daemon-reload
systemctl --user enable --now aistudio-tts-mcp-http.service
systemctl --user status aistudio-tts-mcp-http.service
```
Lalu di pengaturan MCP Agent Zero (`usr/settings.json`), daftarkan URL `http://host.docker.internal:8789/mcp` dengan tipe `streamable-http`.

---

## Troubleshooting Cepat
- **Error `audio_studio.py` / `align_captions.py` tidak ditemukan:** Pastikan folder `scripts/` ikut ter-clone lengkap, atau set env `VIDEO_STUDIO_SCRIPTS=/path/ke/scripts`.
- **Semua profil `needs_login`:** Jalankan `tts_login_account` atau `./aistudio_tts_project/start_gui_login.sh akun1`, pastikan Chrome tertutup rapi lewat `stop_gui_login.sh` agar *cookies* ke-flush ke disk.
- **Proses Chrome atau Xvfb nyangkut:** Gunakan `stop_gui_login.sh`; worker MCP juga memakai `fcntl.flock` (`/tmp/aistudio_tts_mcp.lock`) untuk mencegah bentrok antar proses paralel.
- **Cek log service HTTP bridge:** `journalctl --user -u aistudio-tts-mcp-http.service -n 50 --no-pager`.
