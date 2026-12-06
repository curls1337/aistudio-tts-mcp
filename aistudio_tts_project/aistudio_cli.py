"""
AI Studio TTS Automation CLI with Playwright (Multi-Platform & Multi-Profile Support)
Fitur:
1. Multi-Profile / Multi-Akun:
   - Simpan banyak profil (akun1, akun2, akun3, dll.)
   - Auto-Login menggunakan kredensial email|password|2fa_secret (dari Google_AI_Ultra_Pro browser_login.py)
   - Otomatis ganti akun (Auto-Rotate) jika akun saat ini terkena limit / quota habis
   - Perintah --login-account dan --import-accounts untuk import akun otomatis
   - Perintah --add-profile untuk login akun baru dengan mudah
   - Perintah --list-profiles untuk melihat daftar semua akun
2. Multi-Platform: Mendukung Windows dan Linux Server
3. Tambah Speech Block Satu per Satu (One by One)
4. Pilih Suara & Gaya (Voice & Style)
5. Isi Teks & Sisipkan Ekspresi (<gasp>, <laugh>, dll.)
6. Klik 'Run Ctrl ↵'
7. AUTO-DOWNLOAD File Audio (.wav) ke folder outputs/
8. AUTO-GENERATE File Metadata JSON (.json) untuk digunakan di local server
9. AUTO-CLOSE BROWSER setelah selesai
"""

import sys
import os
import time
import json
import base64
import datetime
import argparse
import shutil
from pathlib import Path
from playwright.sync_api import sync_playwright, Page, BrowserContext
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm

# Import Auto-Login engine (diadaptasi dari browser_login.py)
from auto_login import (
    login_google_account,
    parse_account_string,
    parse_accounts_file,
    generate_totp
)

console = Console()

AI_STUDIO_TTS_URL = "https://aistudio.google.com/generate-speech?model=gemini-3.8-flash-tts"
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
PROFILES_DIR = os.path.join(BASE_DIR, "profiles")
PROFILES_CONFIG_PATH = os.path.join(BASE_DIR, "profiles.json")

os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(PROFILES_DIR, exist_ok=True)


# ==========================================
# MULTI-PROFILE MANAGER
# ==========================================

def load_profiles_config() -> dict:
    """Membaca konfigurasi multi-profile."""
    default_config = {
        "active_profile": "default",
        "profiles": ["default"],
        "profiles_info": {
            "default": {
                "created_at": datetime.datetime.now().isoformat(),
                "last_used": None,
                "status": "active"
            }
        }
    }
    if not os.path.exists(PROFILES_CONFIG_PATH):
        legacy_dir = os.path.join(BASE_DIR, "chrome_profile")
        if os.path.exists(legacy_dir):
            default_config["profiles_info"]["default"]["note"] = "Migrasi dari chrome_profile bawaan"
        save_profiles_config(default_config)
        return default_config

    try:
        with open(PROFILES_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
            if "profiles" not in cfg or not cfg["profiles"]:
                cfg["profiles"] = ["default"]
            if "active_profile" not in cfg:
                cfg["active_profile"] = cfg["profiles"][0]
            if "profiles_info" not in cfg:
                cfg["profiles_info"] = {}
            return cfg
    except Exception:
        return default_config


def save_profiles_config(cfg: dict):
    """Menyimpan konfigurasi multi-profile."""
    with open(PROFILES_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def get_profile_dir(profile_name: str) -> str:
    """Mendapatkan path direktori data browser untuk profil tertentu."""
    if profile_name == "default":
        legacy_dir = os.path.join(BASE_DIR, "chrome_profile")
        if os.path.exists(legacy_dir):
            return legacy_dir
    
    target_dir = os.path.join(PROFILES_DIR, profile_name)
    os.makedirs(target_dir, exist_ok=True)
    return target_dir


def get_next_profile(current_profile: str) -> str:
    """Mendapatkan profil berikutnya secara round-robin untuk rotasi jika limit."""
    cfg = load_profiles_config()
    profiles = cfg.get("profiles", ["default"])
    if len(profiles) <= 1:
        return current_profile

    try:
        idx = profiles.index(current_profile)
        next_idx = (idx + 1) % len(profiles)
        next_prof = profiles[next_idx]
    except ValueError:
        next_prof = profiles[0]

    cfg["active_profile"] = next_prof
    save_profiles_config(cfg)
    return next_prof


def display_profiles():
    """Menampilkan tabel profil yang terdaftar."""
    cfg = load_profiles_config()
    active = cfg.get("active_profile", "default")
    profiles = cfg.get("profiles", ["default"])
    info = cfg.get("profiles_info", {})

    table = Table(title="Daftar Profil Google AI Studio", border_style="cyan")
    table.add_column("No", style="dim", width=4)
    table.add_column("Nama Profil", style="bold")
    table.add_column("Status Aktif", style="cyan")
    table.add_column("Email Akun", style="magenta")
    table.add_column("Folder Penyimpanan", style="dim")
    table.add_column("Terakhir Digunakan", style="yellow")

    for i, p_name in enumerate(profiles, 1):
        is_active = "[bold green]★ AKTIF[/bold green]" if p_name == active else "[dim]-[/dim]"
        p_dir = get_profile_dir(p_name)
        p_info = info.get(p_name, {})
        email_str = p_info.get("email") or "(Belum dicatat)"
        last_used = p_info.get("last_used") or "Belum pernah"
        table.add_row(str(i), p_name, is_active, email_str, p_dir, last_used)

    console.print(table)
    console.print(f"[dim]Total {len(profiles)} profil terdaftar. Profil aktif saat ini: [bold green]{active}[/bold green][/dim]\n")


def auto_login_profile(account_str: str, profile_name: str = None, headless: bool = False) -> bool:
    """
    Login otomatis ke akun Google menggunakan email|password|2fa_secret
    dan menyimpannya ke profil tertentu.
    """
    acc = parse_account_string(account_str)
    if not acc["email"] or not acc["password"]:
        console.print("[bold red]Format akun salah! Gunakan: email|password|2fa_secret[/bold red]")
        return False

    cfg = load_profiles_config()
    if not profile_name:
        # Gunakan username email sebagai nama profil default (misal user123 dari user123@gmail.com)
        user_part = acc["email"].split("@")[0].replace(".", "_")
        profile_name = f"akun_{user_part}"

    profile_name = profile_name.strip().replace(" ", "_")
    profile_dir = get_profile_dir(profile_name)

    console.print(Panel(
        f"[bold cyan]Auto-Login Google AI Studio[/bold cyan]\n\n"
        f"Email       : [bold white]{acc['email']}[/bold white]\n"
        f"Nama Profil : [yellow]{profile_name}[/yellow]\n"
        f"Folder Data : [dim]{profile_dir}[/dim]\n"
        f"2FA Secret  : {'[green]Tersedia[/green]' if acc['totp'] else '[yellow]Tidak ada[/yellow]'}",
        border_style="cyan"
    ))

    # Pastikan browser lama tertutup
    close_browser_and_cleanup()

    success, detail = login_google_account(
        email=acc["email"],
        password=acc["password"],
        totp_secret=acc["totp"],
        profile_dir=profile_dir,
        target_url=AI_STUDIO_TTS_URL,
        headless=headless,
        log_func=lambda msg: console.print(f"[dim]{msg}[/dim]")
    )

    if success:
        if profile_name not in cfg["profiles"]:
            cfg["profiles"].append(profile_name)
        cfg["profiles_info"][profile_name] = {
            "email": acc["email"],
            "created_at": datetime.datetime.now().isoformat(),
            "last_used": None,
            "status": "ready"
        }
        cfg["active_profile"] = profile_name
        save_profiles_config(cfg)
        console.print(Panel(
            f"[bold green]✓ AUTO-LOGIN BERHASIL![/bold green]\n\n"
            f"Akun [white]{acc['email']}[/white] berhasil disimpan ke profil [yellow]{profile_name}[/yellow].\n"
            "Profil ini sekarang aktif dan siap digunakan untuk TTS!",
            border_style="green"
        ))
        return True
    else:
        console.print(f"[bold red]Gagal auto-login: {detail}[/bold red]")
        return False


def import_accounts_from_file(file_path: str, headless: bool = False):
    """Membaca file accounts.txt dan melakukan auto-login untuk semua akun secara batch."""
    path = Path(file_path)
    if not path.is_file():
        console.print(f"[bold red]File '{file_path}' tidak ditemukan![/bold red]")
        return

    accounts = parse_accounts_file(file_path)
    if not accounts:
        console.print(f"[yellow]Tidak ada akun yang valid di '{file_path}'. Format per baris: email|password|2fa_secret[/yellow]")
        return

    console.print(f"[bold cyan]Ditemukan {len(accounts)} akun untuk di-import dari {file_path}...[/bold cyan]")
    success_count = 0

    for i, acc in enumerate(accounts, 1):
        user_part = acc["email"].split("@")[0].replace(".", "_")
        prof_name = f"akun_{user_part}"
        console.print(f"\n[bold yellow]─── [{i}/{len(accounts)}] Memproses Akun: {acc['email']} ───[/bold yellow]")
        raw_str = f"{acc['email']}|{acc['password']}|{acc['totp']}"
        ok = auto_login_profile(raw_str, profile_name=prof_name, headless=headless)
        if ok:
            success_count += 1
        time.sleep(2.0)

    console.print(f"\n[bold green]Selesai! {success_count}/{len(accounts)} akun berhasil di-import dan tersimpan di profiles/![/bold green]")


def setup_new_profile(profile_name: str):
    """
    Membuka Chrome dengan profil baru untuk login akun Google (manual).
    """
    cfg = load_profiles_config()
    profile_name = profile_name.strip().replace(" ", "_")
    if not profile_name:
        console.print("[red]Nama profil tidak boleh kosong![/red]")
        return

    profile_dir = get_profile_dir(profile_name)
    if profile_name not in cfg["profiles"]:
        cfg["profiles"].append(profile_name)
    
    cfg["profiles_info"][profile_name] = {
        "created_at": datetime.datetime.now().isoformat(),
        "last_used": None,
        "status": "ready"
    }
    cfg["active_profile"] = profile_name
    save_profiles_config(cfg)

    console.print(Panel(
        f"[bold cyan]Menyiapkan Profil Baru: '{profile_name}'[/bold cyan]\n\n"
        f"Folder Data: [yellow]{profile_dir}[/yellow]\n"
        "Chrome akan terbuka tanpa banner automasi.\n"
        "Silakan [bold green]login akun Google Anda[/bold green] di jendela tersebut.\n"
        "Setelah login dan halaman AI Studio terbuka, Anda bisa menutup jendela Chrome tersebut.",
        border_style="cyan"
    ))

    close_browser_and_cleanup()

    chrome_path = find_chrome_executable()
    import subprocess
    cmd = [
        chrome_path,
        "--remote-debugging-port=9222",
        f"--user-data-dir={profile_dir}",
        "--no-first-run",
        "--no-default-browser-check",
        AI_STUDIO_TTS_URL
    ]
    subprocess.Popen(cmd)

    Prompt.ask("\n[bold green]Tekan [ENTER] di sini setelah Anda selesai login di Chrome...[/bold green]")
    close_browser_and_cleanup()
    console.print(f"[bold green]✓ Profil '{profile_name}' berhasil disimpan dan siap digunakan![/bold green]")


# ==========================================
# BROWSER & PLATFORM UTILS
# ==========================================

def find_chrome_executable() -> str:
    """Mencari lokasi binary Google Chrome / Chromium di Windows dan Linux."""
    if sys.platform.startswith("win"):
        candidates = [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe")
        ]
    elif sys.platform.startswith("darwin"):
        candidates = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        ]
    else:
        candidates = [
            "/usr/bin/google-chrome",
            "/usr/bin/google-chrome-stable",
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
            shutil.which("google-chrome") or "",
            shutil.which("google-chrome-stable") or "",
            shutil.which("chromium") or "",
            shutil.which("chromium-browser") or ""
        ]

    for path in candidates:
        if path and os.path.exists(path):
            return path

    return "google-chrome"


def close_browser_and_cleanup(browser=None):
    """Menutup browser dan mematikan proses Chrome port 9222 agar benar-benar tertutup bersih."""
    if browser:
        try:
            browser.close()
        except Exception:
            pass

    try:
        import psutil
        for conn in psutil.net_connections():
            if conn.laddr and conn.laddr.port == 9222 and conn.pid:
                try:
                    proc = psutil.Process(conn.pid)
                    for child in proc.children(recursive=True):
                        child.kill()
                    proc.kill()
                except Exception:
                    pass
    except Exception:
        pass

    time.sleep(1)


def connect_or_launch_chrome(p, profile_name: str = None) -> tuple[BrowserContext, Page, str]:
    """Membuka Chrome dengan profil tertentu (mendukung multi-profile)."""
    cfg = load_profiles_config()
    current_profile = profile_name or cfg.get("active_profile", "default")
    user_data_dir = get_profile_dir(current_profile)

    if current_profile not in cfg.get("profiles_info", {}):
        cfg.setdefault("profiles_info", {})[current_profile] = {}
    cfg["profiles_info"][current_profile]["last_used"] = datetime.datetime.now().isoformat()
    cfg["active_profile"] = current_profile
    save_profiles_config(cfg)

    chrome_path = find_chrome_executable()

    browser = None
    try:
        browser = p.chromium.connect_over_cdp("http://localhost:9222")
        console.print(f"[bold green]✓ Terhubung ke Chrome port 9222 (Profil: {current_profile})![/bold green]")
    except Exception:
        console.print(f"[cyan]Membuka Chrome dengan Profil: [bold yellow]{current_profile}[/bold yellow]...[/cyan]")
        import subprocess
        cmd = [
            chrome_path,
            "--remote-debugging-port=9222",
            f"--user-data-dir={user_data_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            AI_STUDIO_TTS_URL
        ]
        subprocess.Popen(cmd)

        for _ in range(15):
            time.sleep(1)
            try:
                browser = p.chromium.connect_over_cdp("http://localhost:9222")
                if browser:
                    console.print(f"[bold green]✓ Chrome berhasil dibuka! (Profil: {current_profile})[/bold green]")
                    break
            except Exception:
                pass

    if not browser:
        console.print("[bold red]Gagal menghubungkan ke Chrome di port 9222.[/bold red]")
        sys.exit(1)

    context = browser.contexts[0]
    target_page = None
    for page in context.pages:
        if "aistudio.google.com" in page.url:
            target_page = page
            break

    if not target_page:
        for page in context.pages:
            if "accounts.google.com" in page.url:
                target_page = page
                break

    if not target_page:
        target_page = context.pages[0] if context.pages else context.new_page()
        if "aistudio.google.com" not in target_page.url:
            target_page.goto(AI_STUDIO_TTS_URL)

    return context, target_page, current_profile


def ensure_in_playground(page: Page, timeout: int = 120) -> bool:
    console.print("[cyan]Memeriksa halaman AI Studio...[/cyan]")
    start_time = time.time()
    login_notified = False

    while time.time() - start_time < timeout:
        current_url = page.url

        if "accounts.google.com" in current_url:
            if not login_notified:
                console.print("[bold yellow]ℹ️ Akun belum login di profil ini. Silakan login di browser...[/bold yellow]")
                login_notified = True
            time.sleep(2)
            continue

        textareas = page.locator('textarea[aria-label="Speech block text"]')
        if textareas.count() > 0:
            console.print("[bold green]✓ Berada di Playground TTS dialog![/bold green]")
            return True

        create_dialog = page.get_by_text("Create new dialog")
        if create_dialog.count() > 0 and create_dialog.first.is_visible():
            console.print("[bold green]✓ Menemukan '+ Create new dialog'. Mengklik...[/bold green]")
            create_dialog.first.click()
            time.sleep(2)
            try:
                page.wait_for_selector('textarea[aria-label="Speech block text"]', timeout=10000)
                console.print("[bold green]✓ Berhasil masuk ke Playground dialog TTS![/bold green]")
                return True
            except Exception:
                pass

        time.sleep(1)

    console.print("[bold red]Timeout saat menunggu halaman playground.[/bold red]")
    return False


def get_speech_block_count(page: Page) -> int:
    return page.locator('textarea[aria-label="Speech block text"]').count()


def close_any_dialog(page: Page):
    dialog = page.locator('mat-dialog-container, [role="dialog"]')
    if dialog.count() > 0:
        close_btn = dialog.locator('button:has-text("close"), button[aria-label="Close"], button:has(span:has-text("close"))')
        if close_btn.count() > 0:
            close_btn.first.click()
        else:
            page.keyboard.press("Escape")
        time.sleep(0.5)


def add_one_speech_block(page: Page) -> bool:
    close_any_dialog(page)
    console.print("[cyan]Menambahkan 1 speech block baru...[/cyan]")
    add_btn = page.locator('button:has-text("Add speech block")')
    if add_btn.count() > 0:
        add_btn.first.scroll_into_view_if_needed()
        add_btn.first.click()
        time.sleep(1)
        cnt = get_speech_block_count(page)
        console.print(f"[bold green]✓ 1 Speech block berhasil ditambahkan! (Total block sekarang: {cnt})[/bold green]")
        return True
    return False


def fill_speech_text(page: Page, text: str, block_index: int = -1) -> bool:
    close_any_dialog(page)
    textareas = page.locator('textarea[aria-label="Speech block text"]')
    total = textareas.count()
    if total == 0:
        add_one_speech_block(page)
        textareas = page.locator('textarea[aria-label="Speech block text"]')
        total = textareas.count()

    idx = (total - 1) if block_index == -1 else block_index
    ta = textareas.nth(idx)
    ta.scroll_into_view_if_needed()
    ta.click()
    ta.fill(text)
    ta.evaluate("""el => {
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
    }""")
    console.print(f"[green]✓ Teks berhasil diisi ke Block #{idx + 1}[/green]")
    return True


def select_voice(page: Page, voice_name: str, block_index: int = -1) -> bool:
    close_any_dialog(page)
    console.print(f"[cyan]Memilih suara '{voice_name}'...[/cyan]")
    textareas = page.locator('textarea[aria-label="Speech block text"]')
    total = textareas.count()
    idx = (total - 1) if block_index == -1 else block_index

    speaker_btns = page.locator('button:has-text("Speaker")')
    if speaker_btns.count() > idx:
        btn = speaker_btns.nth(idx)
    elif speaker_btns.count() > 0:
        btn = speaker_btns.first
    else:
        return False

    btn.scroll_into_view_if_needed()
    btn.click()
    time.sleep(1)

    search_input = page.locator('input[placeholder*="Search" i]')
    if search_input.count() > 0:
        search_input.first.fill(voice_name)
        time.sleep(1)
        voice_card = page.locator(f'text="{voice_name}"')
        if voice_card.count() > 0:
            voice_card.first.click()
            console.print(f"[bold green]✓ Suara '{voice_name}' berhasil dipilih![/bold green]")
            time.sleep(0.5)
            close_any_dialog(page)
            return True

    close_any_dialog(page)
    return False


def select_style(page: Page, style_name: str, block_index: int = -1) -> bool:
    close_any_dialog(page)
    console.print(f"[cyan]Memilih style '{style_name}'...[/cyan]")
    textareas = page.locator('textarea[aria-label="Speech block text"]')
    total = textareas.count()
    idx = (total - 1) if block_index == -1 else block_index

    style_btns = page.locator('button[aria-label="Style"], button:has-text("Style")')
    if style_btns.count() > idx:
        btn = style_btns.nth(idx)
    elif style_btns.count() > 0:
        btn = style_btns.first
    else:
        return False

    btn.scroll_into_view_if_needed()
    btn.click()
    time.sleep(0.8)

    opt = page.locator(f'text="{style_name}"')
    if opt.count() > 0:
        opt.first.click()
        console.print(f"[bold green]✓ Style '{style_name}' berhasil dipilih![/bold green]")
        time.sleep(0.5)
        return True

    return False


def click_expression_button(page: Page, block_index: int = -1) -> bool:
    close_any_dialog(page)
    console.print("[cyan]Mengklik tombol '+ Expression'...[/cyan]")
    expr_btns = page.locator('button:has-text("Expression")')
    if expr_btns.count() > 0:
        expr_btns.first.scroll_into_view_if_needed()
        expr_btns.first.click()
        console.print("[bold green]✓ Tombol '+ Expression' diklik![/bold green]")
        return True
    return False


def check_rate_limit_error(page: Page) -> tuple[bool, str]:
    """Mengecek apakah halaman memunculkan pesan error kuota habis / rate limit."""
    error_selectors = [
        'mat-snack-bar-container',
        '[role="alert"]',
        '.error-message',
        '.snack-bar',
        '.mat-mdc-snack-bar-container'
    ]
    limit_keywords = [
        "quota", "rate limit", "exhausted", "try again later",
        "limit reached", "too many requests", "429", "exceeded",
        "resource has been exhausted", "limit"
    ]
    for sel in error_selectors:
        elements = page.locator(sel)
        for i in range(elements.count()):
            txt = elements.nth(i).inner_text().strip()
            txt_lower = txt.lower()
            for kw in limit_keywords:
                if kw in txt_lower:
                    return True, txt
    return False, ""


def extract_current_blocks_metadata(page: Page) -> list:
    textareas = page.locator('textarea[aria-label="Speech block text"]')
    speaker_btns = page.locator('button:has-text("Speaker")')
    style_btns = page.locator('button[aria-label="Style"], button:has-text("Style")')

    blocks_data = []
    for i in range(textareas.count()):
        ta = textareas.nth(i)
        text_val = ta.input_value()

        speaker_raw = speaker_btns.nth(i).inner_text().replace('\n', ' ').strip() if i < speaker_btns.count() else ""
        style_raw = style_btns.nth(i).inner_text().replace('\n', ' ').strip() if i < style_btns.count() else ""

        speaker_clean = speaker_raw.replace("arrow_drop_down", "").strip()
        style_clean = style_raw.replace("arrow_drop_down", "").strip()

        speaker_name = speaker_clean
        voice_name = speaker_clean
        if "-" in speaker_clean:
            parts = speaker_clean.split("-", 1)
            speaker_name = parts[0].strip()
            voice_name = parts[1].strip()

        blocks_data.append({
            "block_index": i + 1,
            "speaker": speaker_name,
            "voice": voice_name,
            "style": style_clean if style_clean and style_clean != "Style" else "Default",
            "text": text_val
        })

    return blocks_data


def run_and_auto_download(page: Page, custom_name: str = None) -> tuple[str, str, bool]:
    close_any_dialog(page)
    console.print("\n[bold yellow]🚀 Mengklik 'Run Ctrl ↵' untuk memproses suara...[/bold yellow]")

    page.keyboard.press("Control+Enter")
    time.sleep(1)

    run_btn = page.locator('button:has-text("Run")')
    if run_btn.count() > 0:
        try:
            run_btn.first.click()
        except Exception:
            pass

    console.print("[cyan]Sedang memproses audio dengan Gemini 3.8 Flash TTS...[/cyan]")

    audio_ready = False
    rate_limited = False
    rate_limit_msg = ""

    for detik in range(35):
        time.sleep(1)

        is_limit, msg = check_rate_limit_error(page)
        if is_limit:
            rate_limited = True
            rate_limit_msg = msg
            console.print(f"\n[bold red]⚠️ PERINGATAN: Terdeteksi limit kuota pada akun ini: {rate_limit_msg}[/bold red]")
            break

        dl_btn = page.locator('button[aria-label="Download"], button:has-text("download")')
        audio_el = page.locator('audio')
        if dl_btn.count() > 0 or (audio_el.count() > 0 and len(audio_el.first.get_attribute('src') or '') > 100):
            audio_ready = True
            console.print(f"[bold green]✓ Audio selesai dibuat dalam {detik+1} detik![/bold green]")
            break

    if rate_limited:
        return None, None, True

    if not audio_ready:
        console.print("[bold red]Gagal mendeteksi audio setelah 35 detik.[/bold red]")
        return None, None, False

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_filename = custom_name if custom_name else f"speech_{timestamp}"
    audio_path = os.path.join(OUTPUTS_DIR, f"{base_filename}.wav")
    json_path = os.path.join(OUTPUTS_DIR, f"{base_filename}.json")

    downloaded = False
    dl_btn = page.locator('button[aria-label="Download"], button:has-text("download")')
    if dl_btn.count() > 0:
        try:
            console.print("[cyan]Mengklik tombol Download secara otomatis...[/cyan]")
            with page.expect_download(timeout=6000) as download_info:
                dl_btn.first.click()
            download = download_info.value
            download.save_as(audio_path)
            downloaded = True
            console.print(f"[bold green]✓ File audio berhasil di-download ke:[/bold green] {audio_path}")
        except Exception:
            pass

    if not downloaded:
        try:
            audio_el = page.locator('audio').first
            src = audio_el.get_attribute('src')
            if src and src.startswith('data:audio/'):
                _, b64_data = src.split(',', 1)
                audio_bytes = base64.b64decode(b64_data)
                with open(audio_path, 'wb') as f:
                    f.write(audio_bytes)
                downloaded = True
                console.print(f"[bold green]✓ File audio berhasil diekstrak dan disimpan ke:[/bold green] {audio_path}")
        except Exception as e:
            console.print(f"[bold red]Gagal menyimpan audio: {e}[/bold red]")
            return None, None, False

    duration_str = None
    time_els = page.locator('div:has-text("0:"), span:has-text("0:")')
    for i in range(time_els.count()):
        txt = time_els.nth(i).inner_text().strip()
        if ":" in txt and len(txt) <= 8 and txt != "0:00":
            duration_str = txt
            break

    file_size = os.path.getsize(audio_path) if os.path.exists(audio_path) else 0
    blocks_meta = extract_current_blocks_metadata(page)
    cfg = load_profiles_config()
    current_prof = cfg.get("active_profile", "default")

    metadata = {
        "id": base_filename,
        "timestamp": datetime.datetime.now().isoformat(),
        "model": "gemini-3.8-flash-tts",
        "profile_used": current_prof,
        "status": "success",
        "audio": {
            "filename": f"{base_filename}.wav",
            "filepath": audio_path,
            "format": "wav",
            "size_bytes": file_size,
            "duration": duration_str or "auto"
        },
        "total_blocks": len(blocks_meta),
        "dialogue": blocks_meta
    }

    with open(json_path, 'w', encoding='utf-8') as jf:
        json.dump(metadata, jf, indent=2, ensure_ascii=False)

    console.print(Panel(
        f"[bold green]🎉 PROSES SELESAI & AUTO-DOWNLOAD BERHASIL![/bold green]\n\n"
        f"👤 [bold]Profil Akun:[/bold] [yellow]{current_prof}[/yellow]\n"
        f"🎵 [bold]File Audio :[/bold] [cyan]{audio_path}[/cyan] ({file_size:,} bytes)\n"
        f"📄 [bold]File JSON  :[/bold] [yellow]{json_path}[/yellow]\n"
        f"⏱️ [bold]Total Block:[/bold] {len(blocks_meta)} block dialog",
        border_style="green"
    ))

    return audio_path, json_path, False


def execute_with_auto_rotate(run_action_fn, max_retries: int = None):
    cfg = load_profiles_config()
    profiles = cfg.get("profiles", ["default"])
    retries = max_retries if max_retries is not None else len(profiles)

    for attempt in range(retries):
        current_prof = cfg.get("active_profile", "default")
        console.print(f"\n[cyan]Menjalankan dengan Profil: [bold yellow]{current_prof}[/bold yellow] (Percobaan {attempt+1}/{retries})...[/cyan]")

        with sync_playwright() as p:
            browser_obj = None
            context, page, active_prof = connect_or_launch_chrome(p, profile_name=current_prof)
            try:
                browser_obj = context.browser
            except Exception:
                pass

            if not ensure_in_playground(page):
                close_browser_and_cleanup(browser_obj)
                continue

            success, is_limited = run_action_fn(page)
            close_browser_and_cleanup(browser_obj)

            if success:
                return True

            if is_limited and len(profiles) > 1:
                next_prof = get_next_profile(current_prof)
                console.print(Panel(
                    f"[bold yellow]⚠️ Akun '{current_prof}' terkena limit kuota![/bold yellow]\n"
                    f"🔄 [bold green]Mengganti ke profil berikutnya: '{next_prof}'...[/bold green]",
                    border_style="yellow"
                ))
                cfg = load_profiles_config()
                time.sleep(2)
            else:
                if is_limited:
                    console.print("[bold red]Hanya ada 1 profil yang terdaftar. Tambahkan profil baru dengan --add-profile atau --login-account untuk auto-rotate.[/bold red]")
                break

    return False


def process_script_file(page: Page, file_path: str) -> tuple[bool, bool]:
    path = Path(file_path)
    if not path.exists():
        console.print(f"[bold red]File '{file_path}' tidak ditemukan![/bold red]")
        return False, False

    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]

    console.print(f"[cyan]Memproses {len(lines)} baris naskah satu per satu...[/cyan]")
    for i, line in enumerate(lines, 1):
        parts = [p.strip() for p in line.split("|")]
        voice = parts[0] if len(parts) >= 2 else None
        style = parts[1] if len(parts) >= 3 else None
        text = parts[-1]

        console.print(f"\n[yellow]─── Memproses Baris #{i} ───[/yellow]")
        current_blocks = get_speech_block_count(page)
        if current_blocks < i:
            add_one_speech_block(page)

        block_idx = i - 1
        if voice:
            select_voice(page, voice, block_index=block_idx)
        if style:
            select_style(page, style, block_index=block_idx)

        fill_speech_text(page, text, block_index=block_idx)
        time.sleep(0.5)

    console.print("\n[bold green]Semua baris naskah selesai dimasukkan satu per satu![/bold green]")
    audio_path, json_path, is_limit = run_and_auto_download(page, custom_name=path.stem)
    if is_limit:
        return False, True
    return bool(audio_path), False


def interactive_menu(page: Page, browser=None):
    while True:
        blocks_count = get_speech_block_count(page)
        cfg = load_profiles_config()
        current_prof = cfg.get("active_profile", "default")

        console.print("\n" + "="*50)
        console.print(f"[bold cyan]🤖 AI STUDIO TTS AUTOMATION CLI[/bold cyan]")
        console.print(f"👤 Profil Aktif: [bold yellow]{current_prof}[/bold yellow] | Total Block: [yellow]{blocks_count}[/yellow]")
        console.print("="*50)
        console.print("1. [bold green]+ Tambah 1 Speech Block Baru[/bold green] (Buat satu per satu)")
        console.print("2. [bold]Isi Teks ke Block[/bold]")
        console.print("3. [bold]Pilih Suara (Voice)[/bold] (Koda, Fola, Kira, dll.)")
        console.print("4. [bold]Pilih Gaya (Style)[/bold] (Whisper, Friendly, dll.)")
        console.print("5. [bold]Klik Tombol + Expression[/bold]")
        console.print("6. [bold red]🚀 KLIK 'RUN' -> AUTO DOWNLOAD AUDIO & BUAT JSON[/bold red]")
        console.print("7. [bold magenta]Batch Import dari File Naskah (sample_naskah.txt)[/bold magenta]")
        console.print("8. [bold blue]👥 Kelola Profil Akun (Tambah Akun Baru / Auto-Login / Ganti Akun)[/bold blue]")
        console.print("0. [bold red]Keluar & Tutup Browser (Auto-Close)[/bold red]")
        console.print("="*50)

        choice = Prompt.ask("Pilih menu", choices=["1", "2", "3", "4", "5", "6", "7", "8", "0"], default="6")
        if choice == "1":
            add_one_speech_block(page)
        elif choice == "2":
            text = Prompt.ask("Masukkan teks")
            fill_speech_text(page, text)
        elif choice == "3":
            voice = Prompt.ask("Nama suara (contoh: Koda, Fola, Kira, Brio)")
            select_voice(page, voice)
        elif choice == "4":
            style = Prompt.ask("Nama style (contoh: Whisper, Friendly, Narration)")
            select_style(page, style)
        elif choice == "5":
            click_expression_button(page)
        elif choice == "6":
            name = Prompt.ask("Nama file output (kosongkan untuk otomatis tanggal)", default="")
            _, _, is_limit = run_and_auto_download(page, custom_name=name if name else None)
            if is_limit:
                console.print("[yellow]Akun terkena limit. Anda dapat mengganti akun di menu nomor 8.[/yellow]")
            auto_close = Prompt.ask("Apakah ingin langsung menutup browser sekarang?", choices=["y", "n"], default="y")
            if auto_close.lower() == "y":
                close_browser_and_cleanup(browser)
                break
        elif choice == "7":
            fname = Prompt.ask("Nama file naskah", default="sample_naskah.txt")
            process_script_file(page, fname)
            close_browser_and_cleanup(browser)
            break
        elif choice == "8":
            manage_profiles_menu(browser)
            break
        elif choice == "0":
            close_browser_and_cleanup(browser)
            break


def add_account_interactive():
    """Wizard interaktif untuk menambah akun baru (Auto-login atau Manual)."""
    close_browser_and_cleanup()
    console.print(Panel(
        "[bold cyan]TAMBAH PROFIL GOOGLE AI STUDIO (AKUN BARU)[/bold cyan]\n\n"
        "[1] [bold green]Login Otomatis (Email, Password, 2FA)[/bold green] - CEPAT & OTOMATIS\n"
        "[2] [bold]Login Manual (Buka Chrome di layar dan ketik sendiri)[/bold]\n"
        "[0] Batal / Keluar",
        border_style="cyan"
    ))
    mode = Prompt.ask("Pilih metode login", choices=["1", "2", "0"], default="1")
    if mode == "0":
        return

    if mode == "1":
        console.print("\n[bold yellow]Masukkan kredensial akun Google:[/bold yellow]")
        console.print("[dim]Tips: Anda bisa langsung paste 'email|password|2fa_secret' sekaligus,[/dim]")
        console.print("[dim]atau cukup masukkan Email saja terlebih dahulu.[/dim]\n")
        raw_input = Prompt.ask("Kredensial atau Email")
        raw_input = raw_input.strip()
        if not raw_input:
            console.print("[bold red][ERROR] Kredensial tidak boleh kosong![/bold red]")
            return

        parsed = parse_account_string(raw_input)
        email = parsed["email"]
        password = parsed["password"]
        totp = parsed["totp"]

        if not password:
            password = Prompt.ask("Password Akun Google", password=True)
            if not password:
                console.print("[bold red][ERROR] Password tidak boleh kosong![/bold red]")
                return

        if not totp:
            totp = Prompt.ask("2FA TOTP Secret Key (kosongkan jika akun tidak memakai 2FA)", default="")

        suggested_name = email.split("@")[0].replace(".", "_")
        prof_name = Prompt.ask(f"Nama profil akun ini (default: {suggested_name})", default=suggested_name)

        cred_str = f"{email}|{password}|{totp}"
        auto_login_profile(cred_str, profile_name=prof_name)
    else:
        name = Prompt.ask("Masukkan nama profil baru (contoh: akun2, akun3)")
        if not name.strip():
            console.print("[bold red][ERROR] Nama profil tidak boleh kosong![/bold red]")
            return
        setup_new_profile(name.strip())


def manage_profiles_menu(browser=None):
    """Submenu untuk mengelola multi-profile."""
    close_browser_and_cleanup(browser)
    while True:
        display_profiles()
        console.print("[bold cyan]Menu Kelola Profil:[/bold cyan]")
        console.print("1. [bold green]Login Otomatis Akun Baru (Email|Pass|2FA)[/bold green] - CEPAT")
        console.print("2. [bold]Tambah Akun Baru Manual (Buka Browser)[/bold]")
        console.print("3. [bold]Import Batch Akun dari accounts.txt[/bold]")
        console.print("4. [bold]Ganti Profil Aktif[/bold]")
        console.print("0. [bold red]Kembali ke Menu Utama[/bold red]")
        p_choice = Prompt.ask("Pilih menu profil", choices=["1", "2", "3", "4", "0"], default="1")

        if p_choice == "1":
            add_account_interactive()
        elif p_choice == "2":
            name = Prompt.ask("Masukkan nama profil baru (contoh: akun2, akun_cadangan)")
            if name.strip():
                setup_new_profile(name.strip())
        elif p_choice == "3":
            fpath = Prompt.ask("Masukkan path file akun", default="accounts.txt")
            import_accounts_from_file(fpath)
        elif p_choice == "4":
            cfg = load_profiles_config()
            p_list = cfg.get("profiles", ["default"])
            name = Prompt.ask("Pilih nama profil aktif", choices=p_list)
            cfg["active_profile"] = name
            save_profiles_config(cfg)
            console.print(f"[bold green]✓ Profil aktif berhasil diubah menjadi: '{name}'[/bold green]\n")
        elif p_choice == "0":
            break


def main():
    parser = argparse.ArgumentParser(description="Google AI Studio TTS Automation via Playwright CLI (Multi-Profile & Anti-Detection)")
    parser.add_argument("--profile", "-p", help="Pilih profil akun yang ingin digunakan (contoh: default, akun2)")
    parser.add_argument("--add-account", action="store_true", help="Wizard interaktif untuk menambah akun baru (Auto-login / Manual)")
    parser.add_argument("--manage-profiles", action="store_true", help="Buka menu pengelolaan multi-profile")
    parser.add_argument("--login-account", help="Login akun otomatis menggunakan format 'email|password|2fa_secret'")
    parser.add_argument("--import-accounts", help="Import dan login otomatis batch akun dari file (contoh: accounts.txt)")
    parser.add_argument("--add-profile", help="Tambahkan profil baru dan buka Chrome untuk login akun Google manual")
    parser.add_argument("--list-profiles", action="store_true", help="Tampilkan daftar semua profil yang tersimpan")
    parser.add_argument("--switch-profile", help="Ganti profil default yang aktif")
    parser.add_argument("--auto-rotate", action="store_true", help="Otomatis ganti ke akun berikutnya jika akun terkena limit kuota")

    parser.add_argument("--file", "-f", help="Path file naskah (Format: Voice | Style | Text)")
    parser.add_argument("--text", "-t", help="Teks untuk diisi ke block")
    parser.add_argument("--voice", "-v", help="Nama suara (Koda, Fola, Kira, dll.)")
    parser.add_argument("--style", "-s", help="Nama style (Whisper, Friendly, dll.)")
    parser.add_argument("--add-block", action="store_true", help="Tambah 1 block baru")
    parser.add_argument("--run", "-r", action="store_true", help="Klik Run, auto download audio WAV, simpan JSON, lalu auto-close browser")
    parser.add_argument("--output-name", "-o", help="Nama file audio dan JSON kustom (tanpa ekstensi)")
    parser.add_argument("--keep-open", action="store_true", help="Biarkan browser tetap terbuka setelah selesai")
    parser.add_argument("--headless", action="store_true", help="Jalankan browser di background tanpa tampilan GUI")
    args = parser.parse_args()

    # 1. Perintah login / manajemen akun
    if args.add_account:
        add_account_interactive()
        return

    if args.manage_profiles:
        manage_profiles_menu()
        return

    if args.list_profiles:
        display_profiles()
        return

    if args.login_account:
        auto_login_profile(args.login_account, profile_name=args.profile, headless=args.headless)
        return

    if args.import_accounts:
        import_accounts_from_file(args.import_accounts, headless=args.headless)
        return

    if args.add_profile:
        setup_new_profile(args.add_profile)
        return

    if args.switch_profile:
        cfg = load_profiles_config()
        if args.switch_profile in cfg.get("profiles", []):
            cfg["active_profile"] = args.switch_profile
            save_profiles_config(cfg)
            console.print(f"[bold green]✓ Profil aktif diubah menjadi: '{args.switch_profile}'[/bold green]")
        else:
            console.print(f"[red]Profil '{args.switch_profile}' tidak ditemukan! Gunakan --list-profiles untuk melihat daftar.[/red]")
        return

    # Tentukan profil aktif
    cfg = load_profiles_config()
    if args.profile:
        if args.profile not in cfg.get("profiles", []):
            console.print(f"[yellow]Profil '{args.profile}' belum terdaftar. Menambahkan otomatis...[/yellow]")
            cfg.setdefault("profiles", []).append(args.profile)
            cfg.setdefault("profiles_info", {})[args.profile] = {
                "created_at": datetime.datetime.now().isoformat(),
                "last_used": None,
                "status": "ready"
            }
        cfg["active_profile"] = args.profile
        save_profiles_config(cfg)

    active_profile_name = cfg.get("active_profile", "default")

    console.print(Panel.fit(
        f"[bold cyan]Google AI Studio TTS Automation (Playwright CLI)[/bold cyan]\n"
        f"[dim]Model: gemini-3.8-flash-tts | Profil Aktif: [bold yellow]{active_profile_name}[/bold yellow] | Auto-Rotate Limit[/dim]",
        border_style="cyan"
    ))

    # 2. Eksekusi dengan Auto-Rotate jika diminta atau jika ada argumen generate
    if args.auto_rotate and (args.file or args.run or args.text):
        def action(page: Page):
            if args.file:
                return process_script_file(page, args.file)
            else:
                if args.add_block:
                    add_one_speech_block(page)
                if args.voice:
                    select_voice(page, args.voice)
                if args.style:
                    select_style(page, args.style)
                if args.text:
                    fill_speech_text(page, args.text)
                audio_p, json_p, is_limit = run_and_auto_download(page, custom_name=args.output_name)
                if is_limit:
                    return False, True
                return bool(audio_p), False

        execute_with_auto_rotate(action)
        return

    # 3. Eksekusi standar dengan profil aktif saat ini
    with sync_playwright() as p:
        browser_obj = None
        context, page, prof_used = connect_or_launch_chrome(p, profile_name=active_profile_name)
        try:
            browser_obj = context.browser
        except Exception:
            pass

        if not ensure_in_playground(page):
            close_browser_and_cleanup(browser_obj)
            return

        if args.file:
            process_script_file(page, args.file)
            if not args.keep_open:
                close_browser_and_cleanup(browser_obj)
        elif args.text or args.voice or args.style or args.add_block or args.run:
            if args.add_block:
                add_one_speech_block(page)
            if args.voice:
                select_voice(page, args.voice)
            if args.style:
                select_style(page, args.style)
            if args.text:
                fill_speech_text(page, args.text)
            if args.run:
                audio_path, json_path, is_limit = run_and_auto_download(page, custom_name=args.output_name)
                if is_limit:
                    console.print("\n[yellow]Tips: Jalankan dengan flag --auto-rotate agar otomatis berganti ke akun lain saat limit![/yellow]")
                if not args.keep_open:
                    close_browser_and_cleanup(browser_obj)
        else:
            interactive_menu(page, browser=browser_obj)


if __name__ == "__main__":
    main()
