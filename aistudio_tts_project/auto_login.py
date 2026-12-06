"""
Google Account Auto-Login for AI Studio TTS
Diadaptasi dari Google_AI_Ultra_Pro (browser_login.py)
Fitur:
- Login otomatis menggunakan Email, Password, dan 2FA TOTP Secret
- Menggunakan Playwright native channel="chrome"
- Penanganan otomatis tombol 2FA Google Authenticator
- Otomatis melewati layar konfirmasi Google (Recovery Info Cancel, Home Address Skip, I Agree, dll.)
- Menyimpan sesi login permanen ke folder profiles/
"""

import sys
import os
import time
import re
import json
import base64
import hmac
import struct
import hashlib
import unicodedata
import subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright

AI_STUDIO_TTS_URL = "https://aistudio.google.com/generate-speech?model=gemini-3.8-flash-tts"


def find_chrome_executable() -> str:
    """Mencari lokasi binary Google Chrome / Chromium di Windows dan Linux."""
    if sys.platform.startswith("win"):
        candidates = [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe")
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        return r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    elif sys.platform.startswith("darwin"):
        return "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    else:
        candidates = [
            "/usr/bin/google-chrome",
            "/usr/bin/google-chrome-stable",
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        return "google-chrome"


def kill_chrome_on_port(port: int = 9222):
    """Mematikan proses Chrome pada port debug tertentu."""
    try:
        import psutil
        for conn in psutil.net_connections():
            if conn.laddr and conn.laddr.port == port and conn.pid:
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


def generate_totp(secret: str, digits: int = 6, period: int = 30) -> tuple[str, int]:
    """Menghasilkan kode 6 digit Google Authenticator (RFC 6238 TOTP) dari secret key."""
    cleaned = re.sub(r"[^A-Za-z2-7]", "", secret or "").upper()
    if not cleaned:
        return "", 0
    cleaned += "=" * ((8 - len(cleaned) % 8) % 8)
    try:
        key = base64.b32decode(cleaned)
    except Exception:
        return "", 0
    now = int(time.time())
    ctr = now // period
    rem = period - (now % period)
    mac = hmac.new(key, struct.pack(">Q", ctr), hashlib.sha1).digest()
    off = mac[-1] & 0x0F
    code = (struct.unpack(">I", mac[off:off + 4])[0] & 0x7FFFFFFF) % (10 ** digits)
    return str(code).zfill(digits), rem


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return text.lower()


def select_google_authenticator_option(page, log_func=print) -> bool:
    """Klik opsi Google Authenticator di layar pilihan 2-Step Verification."""
    clicked = False
    try:
        clicked = page.evaluate("""() => {
            const specific = document.querySelector(
                'div[role="link"][data-challengeid="4"], ' +
                'div[role="link"][data-challengetype="6"], ' +
                '[data-challengetype="6"], ' +
                'li[data-challengetype="6"], ' +
                '[data-challengeindex="0"]'
            );
            if (specific) {
                specific.click();
                specific.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
                return true;
            }
            const allElements = [...document.querySelectorAll('*')];
            for (let i = allElements.length - 1; i >= 0; i--) {
                const el = allElements[i];
                const text = el.textContent || '';
                if (text.includes('Google Authenticator') || text.includes('Authenticator')) {
                    const parent = el.closest('li, [role="link"], [role="button"], [data-challengetype], [data-challengeid], div[tabindex]');
                    if (parent) {
                        parent.click();
                        parent.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
                        return true;
                    } else {
                        el.click();
                        el.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
                        return true;
                    }
                }
            }
            return false;
        }""")
    except Exception as e:
        log_func(f"[!] Evaluasi JS pilihan 2FA: {e}")

    if not clicked:
        for sel in [
            "text='Get a verification code from the Google Authenticator app'",
            "text='Dapatkan kode verifikasi dari aplikasi Google Authenticator'",
            "li:has-text('Google Authenticator')",
            "[role='link']:has-text('Google Authenticator')",
            "div[data-challengetype='6']",
            "button:has-text('Google Authenticator')",
            "text='Google Authenticator'",
        ]:
            try:
                loc = page.locator(sel).first
                if loc.is_visible(timeout=500):
                    loc.click(force=True)
                    clicked = True
                    break
            except Exception:
                pass

    return clicked


def click_dismiss_button(page, button_names: list[str], log_func=print) -> bool:
    """Klik tombol dialog penutup (Skip, Cancel, Not now, I agree, dll.)."""
    frames_to_check = [page] + [f for f in page.frames if f != page.main_frame]
    for target in frames_to_check:
        for name in button_names:
            try:
                btn = target.get_by_role("button", name=name, exact=True).first
                if btn.is_visible(timeout=300):
                    btn.scroll_into_view_if_needed(timeout=500)
                    btn.click(timeout=2000)
                    return True
            except Exception:
                pass
            for sel in (
                f"button:text-is('{name}')",
                f"[role='button']:text-is('{name}')",
                f"a:text-is('{name}')",
                f"span:text-is('{name}')",
            ):
                try:
                    loc = target.locator(sel)
                    for idx in range(min(loc.count(), 5)):
                        el = loc.nth(idx)
                        if el.is_visible(timeout=250):
                            el.scroll_into_view_if_needed(timeout=500)
                            el.click(force=True, timeout=2000)
                            return True
                except Exception:
                    pass
    return False


def login_google_account(
    email: str,
    password: str,
    totp_secret: str,
    profile_dir: str,
    target_url: str = AI_STUDIO_TTS_URL,
    headless: bool = False,
    debug_port: int = 9222,
    log_func=print
) -> tuple[bool, str]:
    """
    Menjalankan proses login Google secara otomatis menggunakan Chrome Asli via CDP
    (Mengikuti pola arsitektur anti-blokir D:\survey: spawn native Chrome + connectOverCDP).
    """
    email = email.strip()
    password = password.strip()
    totp_secret = re.sub(r"[\s\-\u200b\u200c\u200d\ufeff]+", "", totp_secret or "").upper()
    os.makedirs(profile_dir, exist_ok=True)

    log_func(f"[*] Memulai login otomatis untuk: {email}")
    log_func(f"[*] Lokasi profil: {profile_dir}")

    # 1. Bersihkan proses Chrome lama pada port debug jika ada
    kill_chrome_on_port(debug_port)

    # 2. Cari executable Chrome Asli
    chrome_path = find_chrome_executable()
    log_func(f"[*] Meluncurkan Chrome Asli di port debug {debug_port}...")

    # Argumen bersih (Mengikuti D:\survey - bebas flag automasi dan tanpa --no-sandbox)
    chrome_args = [
        chrome_path,
        f"--remote-debugging-port={debug_port}",
        f"--user-data-dir={profile_dir}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-infobars",
        "--window-size=1200,800",
        "--disable-popup-blocking",
        "--disable-session-crashed-bubble"
    ]
    if headless:
        chrome_args.append("--headless=new")

    chrome_proc = subprocess.Popen(
        chrome_args,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    browser = None
    try:
        with sync_playwright() as p:
            for attempt in range(15):
                time.sleep(1.0)
                try:
                    browser = p.chromium.connect_over_cdp(f"http://127.0.0.1:{debug_port}")
                    if browser:
                        break
                except Exception:
                    pass

            if not browser:
                log_func(f"[!] Gagal terhubung ke Chrome di port {debug_port}")
                kill_chrome_on_port(debug_port)
                return False, "Failed to connect to Chrome"

            log_func("[+] Chrome Asli terhubung via CDP (Mode Anti-Blokir Aktif)!")
            context = browser.contexts[0] if browser.contexts else browser.new_context()
            page = context.pages[0] if context.pages else context.new_page()

            # Buka halaman login langsung dengan target AI Studio
            login_url = "https://accounts.google.com/ServiceLogin?continue=https%3A%2F%2Faistudio.google.com%2Fgenerate-speech%3Fmodel%3Dgemini-3.8-flash-tts"
            log_func(f"[*] Membuka Google Sign-in...")
            page.goto(login_url, wait_until="domcontentloaded", timeout=45000)
            time.sleep(3.0)

            # Cek jika sudah login sebelumnya di profil ini
            cur_url = page.url
            if "aistudio.google.com" in cur_url and "accounts.google.com" not in cur_url:
                log_func(f"[+] Akun {email} sudah berhasil login sebelumnya!")
                try:
                    browser.close()
                except Exception:
                    pass
                kill_chrome_on_port(debug_port)
                return True, "Already logged in"

            deadline = time.time() + 180
            email_fill_count = 0
            password_fill_count = 0
            totp_fill_count = 0
            clicked_try_another_count = 0
            last_action_time = 0

            while time.time() < deadline:
                cur_url = page.url
                body_text_raw = page.inner_text("body") if page.locator("body").count() > 0 else ""
                body_text = normalize_text(body_text_raw)

                # 1. CEK SUKSES: Berhasil masuk ke Google AI Studio
                if "aistudio.google.com" in cur_url and "accounts.google.com" not in cur_url and "gds.google.com" not in cur_url:
                    log_func(f"[+] LOGIN BERHASIL! Berhasil masuk ke Google AI Studio untuk: {email}")
                    time.sleep(4.0)
                    try:
                        browser.close()
                    except Exception:
                        pass
                    kill_chrome_on_port(debug_port)
                    return True, "Login successful"

                # 2. CEK TAMPILAN 2FA SELECTION ("Choose how you want to sign in")
                is_selection_screen = (
                    "/challenge/selection" in cur_url
                    or "challenge/selection" in cur_url
                    or "choose how you want to sign in" in body_text
                    or "pilih cara anda ingin login" in body_text
                    or ("google authenticator" in body_text and not page.locator("input[type='tel'], input[name='totpPin']").first.is_visible(timeout=300))
                )
                if is_selection_screen:
                    log_func("[*] Layar pemilihan 2FA terdeteksi. Memilih Google Authenticator...")
                    if select_google_authenticator_option(page, log_func=log_func):
                        time.sleep(3.0)
                        continue

                # 3. CEK INPUT KODE 2FA TOTP (6 Digit)
                totp_input = page.locator("input[type='tel'], input[name='totpPin'], #totpPin").first
                if totp_input.is_visible(timeout=500) and totp_fill_count < 4 and time.time() - last_action_time > 4:
                    if not totp_secret:
                        log_func(f"[!] Diminta 2FA tetapi secret key kosong untuk {email}!")
                        try:
                            browser.close()
                        except Exception:
                            pass
                        kill_chrome_on_port(debug_port)
                        return False, "2FA required but secret key missing"

                    code, rem = generate_totp(totp_secret)
                    if rem <= 4:
                        log_func(f"[*] Kode 2FA akan expired dalam {rem}s, menunggu kode baru...")
                        time.sleep(rem + 1)
                        code, rem = generate_totp(totp_secret)

                    log_func(f"[*] Memasukkan kode 2FA Authenticator: {code} (sisa {rem}s, percobaan {totp_fill_count+1}/4)")
                    totp_input.click()
                    totp_input.fill("")
                    totp_input.press_sequentially(code, delay=50)
                    page.keyboard.press("Enter")
                    time.sleep(0.5)
                    nxt_totp = page.locator("#totpNext, button:has-text('Next'), button:has-text('Selanjutnya'), button:has-text('Berikutnya')").first
                    if nxt_totp.is_visible(timeout=500):
                        nxt_totp.click()
                    totp_fill_count += 1
                    last_action_time = time.time()
                    time.sleep(4.0)
                    continue

                # 4. CEK TOMBOL "Try another way" / "Coba cara lain"
                if "/challenge/selection" not in cur_url and "/challenge/totp" not in cur_url and clicked_try_another_count < 2:
                    try_another = page.locator("button:has-text('Try another way'), button:has-text('Coba cara lain'), a:has-text('Try another way'), a:has-text('Coba cara lain')")
                    if try_another.count() > 0 and try_another.first.is_visible(timeout=300):
                        clicked_try_another_count += 1
                        log_func("[*] Mengklik 'Try another way'...")
                        try_another.first.click()
                        time.sleep(3.0)
                        continue

                # 5. CEK INPUT EMAIL
                email_input = page.locator("input[type='email'], input[id='identifierId'], input[name='identifier']").first
                if email_input.is_visible(timeout=500) and email_fill_count < 3 and time.time() - last_action_time > 6:
                    log_func(f"[*] Mengisi email ({email_fill_count+1}/3): {email}")
                    email_input.click()
                    email_input.fill("")
                    email_input.press_sequentially(email, delay=50)
                    page.keyboard.press("Enter")
                    time.sleep(0.5)
                    nxt_id = page.locator("#identifierNext, button:has-text('Next'), button:has-text('Selanjutnya'), button:has-text('Berikutnya')").first
                    if nxt_id.is_visible(timeout=500):
                        nxt_id.click()
                    email_fill_count += 1
                    last_action_time = time.time()
                    time.sleep(3.5)
                    continue

                # 6. CEK INPUT PASSWORD
                pw_input = page.locator("input[type='password'], input[name='password'], input[name='Passwd']").first
                if pw_input.is_visible(timeout=500) and password_fill_count < 3 and time.time() - last_action_time > 6:
                    log_func(f"[*] Mengisi password ({password_fill_count+1}/3)...")
                    pw_input.click()
                    pw_input.fill("")
                    pw_input.press_sequentially(password, delay=50)
                    page.keyboard.press("Enter")
                    time.sleep(0.5)
                    nxt_pw = page.locator("#passwordNext, button:has-text('Next'), button:has-text('Selanjutnya'), button:has-text('Berikutnya')").first
                    if nxt_pw.is_visible(timeout=500):
                        nxt_pw.click()
                    password_fill_count += 1
                    last_action_time = time.time()
                    time.sleep(4.0)
                    continue

                # 7. CEK PASSWORD SALAH ATAU AKUN TIDAK DITEMUKAN
                if any(k in body_text for k in ("wrong password", "sandi salah", "password was changed")):
                    log_func(f"[x] Password salah untuk akun {email}!")
                    try:
                        browser.close()
                    except Exception:
                        pass
                    kill_chrome_on_port(debug_port)
                    return False, "Wrong password"

                if any(k in body_text for k in ("couldn't find your google account", "tidak dapat menemukan akun google anda")):
                    log_func(f"[x] Akun Google tidak ditemukan: {email}")
                    try:
                        browser.close()
                    except Exception:
                        pass
                    kill_chrome_on_port(debug_port)
                    return False, "Account not found"

                # 8. POST-LOGIN DISMISS PROMPTS (Recovery Info, Address, dll.)
                if "make sure that you can always sign in" in body_text or "pastikan anda selalu dapat login" in body_text:
                    log_func("[*] Melewati layar 'Make sure that you can always sign in' (klik Cancel)...")
                    click_dismiss_button(page, ["Cancel", "Batal", "Not now", "Lain kali"], log_func=log_func)
                    time.sleep(2.0)
                    page.goto(target_url, wait_until="domcontentloaded")
                    continue

                if "gds.google.com" in cur_url or "set a home address" in body_text:
                    log_func("[*] Melewati layar 'Set a home address' (klik Skip)...")
                    click_dismiss_button(page, ["Skip", "Lewati", "Not now", "Cancel"], log_func=log_func)
                    time.sleep(2.0)
                    page.goto(target_url, wait_until="domcontentloaded")
                    continue

                if click_dismiss_button(page, [
                    "Skip", "Lewati", "Cancel", "Batal", "Not now", "Lain kali", "Bukan sekarang",
                    "I agree", "Saya setuju", "Confirm", "Konfirmasi", "Done", "Selesai", "Continue"
                ], log_func=log_func):
                    log_func("[*] Mengklik tombol dialog persetujuan Google...")
                    time.sleep(2.5)
                    continue

                # Cek jika ditolak (reject)
                if "/signin/rejected" in cur_url or "/rejected" in cur_url:
                    log_func("[!] Google mendeteksi lingkungan tidak aman / rejected. Beralih ke layar...")
                    time.sleep(4.0)
                    continue

                # Jika terdeteksi captcha atau verifikasi ponsel manual
                if "recaptcha" in body_text or "robot" in body_text or "verify your identity" in body_text or "verifikasi identitas" in body_text:
                    log_func("[!] Google meminta verifikasi keamanan tambahan di layar. Silakan selesaikan di jendela browser...")
                    time.sleep(4.0)
                    continue

                time.sleep(1.5)

            log_func(f"[x] Waktu login habis (timeout 180s) untuk: {email}")
            try:
                browser.close()
            except Exception:
                pass
            kill_chrome_on_port(debug_port)
            return False, "Timeout"

    except Exception as e:
        log_func(f"[!] Terjadi error saat login: {e}")
        kill_chrome_on_port(debug_port)
        return False, str(e)
    finally:
        kill_chrome_on_port(debug_port)


def parse_account_string(raw: str) -> dict:
    """Parse string 'email|password|totp' atau 'email----password----totp'."""
    raw = raw.strip().strip('"').strip("'")
    if "|" in raw:
        parts = [p.strip().strip('"').strip("'") for p in raw.split("|")]
    elif "----" in raw:
        parts = [p.strip().strip('"').strip("'") for p in raw.split("----")]
    elif "," in raw:
        parts = [p.strip().strip('"').strip("'") for p in raw.split(",")]
    else:
        parts = [raw]

    email = parts[0] if len(parts) > 0 else ""
    password = parts[1] if len(parts) > 1 else ""
    totp = parts[2] if len(parts) > 2 else ""

    if email and "@" not in email:
        email = f"{email}@gmail.com"

    return {
        "email": email,
        "password": password,
        "totp": totp
    }


def parse_accounts_file(filepath: str) -> list[dict]:
    """Membaca file accounts.txt."""
    path = Path(filepath)
    if not path.is_file():
        return []
    results = []
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        acc = parse_account_string(line)
        if acc["email"] and acc["password"]:
            results.append(acc)
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Auto-Login Google AI Studio")
    parser.add_argument("account", nargs="?", help="String kredensial 'email|password|2fa_secret' atau path file accounts.txt")
    parser.add_argument("--profile", "-p", default="default", help="Nama profil penyimpanan (default: default)")
    parser.add_argument("--headless", action="store_true", help="Jalankan di mode headless (tanpa GUI)")
    args = parser.parse_args()

    if not args.account:
        print("Penggunaan:")
        print("  python auto_login.py \"email@gmail.com|password123|2fa_secret\" --profile akun2")
        print("  python auto_login.py accounts.txt")
        sys.exit(1)

    p_dir = os.path.join(os.path.abspath(os.path.dirname(__file__)), "profiles", args.profile)
    if os.path.isfile(args.account):
        accounts = parse_accounts_file(args.account)
        print(f"[*] Ditemukan {len(accounts)} akun di {args.account}")
        for i, acc in enumerate(accounts, 1):
            prof_name = f"akun_{i}"
            prof_dir = os.path.join(os.path.abspath(os.path.dirname(__file__)), "profiles", prof_name)
            success, detail = login_google_account(
                acc["email"], acc["password"], acc["totp"],
                profile_dir=prof_dir,
                headless=args.headless
            )
            print(f"[{i}/{len(accounts)}] {acc['email']} -> {'SUKSES' if success else 'GAGAL'} ({detail})")
    else:
        acc = parse_account_string(args.account)
        success, detail = login_google_account(
            acc["email"], acc["password"], acc["totp"],
            profile_dir=p_dir,
            headless=args.headless
        )
        print(f"Hasil login: {'SUKSES' if success else 'GAGAL'} ({detail})")
