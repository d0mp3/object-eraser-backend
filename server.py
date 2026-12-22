#!/usr/bin/env python3
"""Backend Object Eraser untuk rilis publik (belum di-deploy).

Tujuan: menyembunyikan REPLICATE_API_TOKEN dari APK, mengatur kuota harian
per perangkat + batas global harian (melindungi saldo Replicate), membatasi
laju permintaan per IP, dan meneruskan inpainting LaMa ke Replicate.
Foto/mask hanya singgah sebagai berkas sementara dan dihapus setelah proses;
isi foto, token, dan secret tidak pernah ditulis ke log.

Hanya memakai pustaka standar Python 3.10+.

Endpoint:
  GET  /health  -> {"ok": true}
  POST /erase   -> body JSON:
      {"device_id": "id-perangkat", "image": "data:image/jpeg;base64,...",
       "mask": "data:image/png;base64,..."}
      balasan sukses: {"output_url": "https://...", "quota_remaining": n}
      balasan gagal:  {"error": "pesan"} dengan kode HTTP sesuai.

Header opsional: X-App-Secret bila env APP_SHARED_SECRET diisi.
Catatan: shared secret di APK bisa dibongkar; untuk rilis publik sungguhan
ganti dengan akun pengguna + verifikasi Play Integrity / Play Billing.
Kuota berkas JSON tidak persisten di hosting gratis (filesystem ephemeral):
setelah restart kuota mulai dari nol lagi. Batas global + rate limit tetap
melindungi saldo dari penyalahgunaan besar-besaran.
"""

import base64
import binascii
import hmac
import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL_VERSION = (
    "dpakkk/image-object-removal:"
    "40e67426e1bf78199d78b36580389fbbdcb4c9cdc2bc2b489e99d713f167b3c5"
)
API_BASE = "https://api.replicate.com/v1"
MAX_BODY_BYTES = 15 * 1024 * 1024
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_MASK_BYTES = 5 * 1024 * 1024
POLL_INTERVAL_S = 2
TIMEOUT_S = 180
DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,128}$")
# Magic bytes per tipe gambar yang diterima.
MAGIC = {
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/webp": (b"RIFF",),  # + "WEBP" di offset 8, dicek terpisah
}


def env(name, default=""):
    return os.environ.get(name, default).strip()


def env_int(name, default):
    try:
        return int(env(name, str(default)))
    except ValueError:
        return default


class Quota:
    """Kuota harian per perangkat + batas global, disimpan di berkas JSON.

    Thread-safe. consume() memesan kuota SEBELUM proses AI berjalan supaya
    permintaan paralel tidak bisa melewati batas; refund() mengembalikan
    kuota bila proses gagal.
    """

    def __init__(self, path, daily_limit, global_daily_limit=0):
        self.path = Path(path)
        self.daily_limit = daily_limit
        self.global_daily_limit = global_daily_limit  # 0 = tanpa batas global
        self._lock = threading.Lock()

    def _load(self):
        try:
            return json.loads(self.path.read_text())
        except Exception:
            return {}

    def _save(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(self.path)

    def _today(self, data):
        today = date.today().isoformat()
        return today, data.get(today, {})

    def remaining(self, device_id):
        with self._lock:
            _, day = self._today(self._load())
            used = day.get(device_id, 0)
            return max(0, self.daily_limit - used)

    def consume(self, device_id):
        """Pesan satu pemakaian. False bila kuota perangkat/global habis."""
        with self._lock:
            today, day = self._today(self._load())
            if day.get(device_id, 0) >= self.daily_limit:
                return False
            if self.global_daily_limit and \
                    sum(day.values()) >= self.global_daily_limit:
                return False
            day[device_id] = day.get(device_id, 0) + 1
            self._save({today: day})  # buang hari-hari lama
            return True

    def refund(self, device_id):
        with self._lock:
            today, day = self._today(self._load())
            if day.get(device_id, 0) > 0:
                day[device_id] -= 1
                self._save({today: day})


class RateLimiter:
    """Batas permintaan per IP per menit (di memori, reset saat restart)."""

    def __init__(self, per_minute):
        self.per_minute = per_minute
        self._hits = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key, now=None):
        if self.per_minute <= 0:
            return True
        now = time.time() if now is None else now
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= now - 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            return True


def build_prediction_body(image_data_uri, mask_data_uri):
    return {
        "version": MODEL_VERSION,
        "input": {
            "image": image_data_uri,
            "mask": mask_data_uri,
            "hd_strategy_resize_limit": 2048,
        },
    }


def parse_output_url(prediction):
    output = prediction.get("output")
    if isinstance(output, str) and output.startswith("https://"):
        return output
    if isinstance(output, list) and output and \
            isinstance(output[0], str) and output[0].startswith("https://"):
        return output[0]
    return None


def replicate_request(method, url, token, body=None):
    req = urllib.request.Request(url, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/json")
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, data=data, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        try:
            payload = json.loads(e.read().decode())
        except Exception:
            payload = {}
        return e.code, payload


def run_erase(token, image_data_uri, mask_data_uri, request_fn=replicate_request,
              sleep_fn=time.sleep, now_fn=time.time):
    """Kirim prediction, poll sampai selesai, kembalikan output_url.

    Melempar ValueError dengan pesan ramah bila gagal. Detail mentah dari
    Replicate tidak diteruskan ke klien (bisa berisi info akun).
    """
    code, prediction = request_fn(
        "POST", f"{API_BASE}/predictions", token,
        build_prediction_body(image_data_uri, mask_data_uri),
    )
    if code not in (200, 201):
        if code in (401, 403):
            raise ValueError("Layanan AI belum terkonfigurasi dengan benar.")
        if code == 402:
            raise ValueError("Saldo layanan AI habis. Coba lagi nanti.")
        if code == 429:
            raise ValueError("Layanan AI sedang sibuk. Coba lagi sebentar.")
        raise ValueError(f"Layanan AI menolak permintaan ({code}).")
    pred_id = prediction.get("id")
    if not pred_id:
        raise ValueError("Layanan AI tidak memberi ID proses.")
    deadline = now_fn() + TIMEOUT_S
    while True:
        status = prediction.get("status")
        if status == "succeeded":
            url = parse_output_url(prediction)
            if not url:
                raise ValueError("AI selesai tetapi tidak ada gambar hasil.")
            return url
        if status in ("failed", "canceled"):
            raise ValueError("AI gagal memproses foto ini. Coba foto lain.")
        if now_fn() > deadline:
            raise ValueError("Proses AI terlalu lama; coba lagi nanti.")
        sleep_fn(POLL_INTERVAL_S)
        code, prediction = request_fn("GET", f"{API_BASE}/predictions/{pred_id}", token)
        if code != 200:
            raise ValueError(f"Gagal memeriksa status AI ({code}).")


def decode_data_uri(data_uri, tmpdir, name, max_bytes=MAX_IMAGE_BYTES):
    """Validasi data URI gambar lalu tulis ke berkas sementara.

    Memeriksa: tipe MIME diizinkan, base64 valid, ukuran, dan magic bytes
    cocok dengan tipe yang diklaim (menolak berkas bukan gambar).
    """
    if not isinstance(data_uri, str) or not data_uri.startswith("data:"):
        raise ValueError("Format gambar tidak valid.")
    header, _, encoded = data_uri.partition(",")
    mime = header[5:].split(";")[0].strip().lower()
    if mime not in MAGIC or ";base64" not in header:
        raise ValueError("Format gambar tidak didukung. Pakai JPEG, PNG, atau WebP.")
    # Tolak sejak awal bila base64 jelas terlalu besar (hemat memori).
    if len(encoded) > (max_bytes * 4 // 3) + 1024:
        raise ValueError("Gambar terlalu besar.")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("Data gambar rusak (base64 tidak valid).")
    if not raw or len(raw) > max_bytes:
        raise ValueError("Gambar terlalu besar.")
    if not any(raw.startswith(m) for m in MAGIC[mime]):
        raise ValueError("Isi berkas bukan gambar yang valid.")
    if mime == "image/webp" and raw[8:12] != b"WEBP":
        raise ValueError("Isi berkas bukan gambar yang valid.")
    path = Path(tmpdir) / name
    path.write_bytes(raw)
    return path


def valid_device_id(device_id):
    return isinstance(device_id, str) and bool(DEVICE_ID_RE.match(device_id))


def make_handler(token, quota, app_secret, rate_limiter=None):
    rate_limiter = rate_limiter or RateLimiter(10)

    class Handler(BaseHTTPRequestHandler):
        timeout = 30  # detik untuk membaca permintaan klien
        server_version = "ObjectEraser/1.0"
        sys_version = ""

        def log_message(self, fmt, *args):
            # Hanya metode, path tanpa query, dan status. Tanpa isi permintaan.
            status = args[1] if len(args) > 1 else ""
            print(f"{self.command} {self.path.split('?')[0]} {status}", flush=True)

        def send_json(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def client_ip(self):
            # Di belakang proxy hosting, IP asli ada di X-Forwarded-For.
            fwd = self.headers.get("X-Forwarded-For", "")
            if fwd:
                return fwd.split(",")[0].strip()
            return self.client_address[0]

        def do_GET(self):
            if self.path.split("?")[0] == "/health":
                self.send_json(200, {"ok": True, "ai_ready": bool(token)})
            else:
                self.send_json(404, {"error": "Tidak ditemukan."})

        def do_POST(self):
            if self.path.split("?")[0] != "/erase":
                return self.send_json(404, {"error": "Tidak ditemukan."})
            if not token:
                return self.send_json(503, {
                    "error": "Backend sudah hidup, tetapi token AI belum "
                             "diisi pemilik. Coba lagi nanti."
                })
            if not rate_limiter.allow(self.client_ip()):
                return self.send_json(429, {
                    "error": "Terlalu banyak permintaan. Tunggu sebentar."
                })
            if app_secret and not hmac.compare_digest(
                    self.headers.get("X-App-Secret", ""), app_secret):
                return self.send_json(401, {"error": "Tidak berwenang."})
            if "application/json" not in self.headers.get("Content-Type", ""):
                return self.send_json(415, {"error": "Content-Type harus JSON."})
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY_BYTES:
                return self.send_json(413, {"error": "Ukuran permintaan tidak valid."})
            try:
                payload = json.loads(self.rfile.read(length).decode())
            except Exception:
                return self.send_json(400, {"error": "Body JSON tidak valid."})
            if not isinstance(payload, dict):
                return self.send_json(400, {"error": "Body JSON tidak valid."})
            device_id = str(payload.get("device_id") or "").strip()
            if not valid_device_id(device_id):
                return self.send_json(400, {"error": "device_id tidak valid."})
            # Pesan kuota dulu (anti balapan paralel); refund bila gagal.
            if not quota.consume(device_id):
                return self.send_json(429, {
                    "error": "Kuota gratis hari ini habis. "
                             "Coba lagi besok atau upgrade premium."
                })
            tmpdir = tempfile.mkdtemp(prefix="object-eraser-")
            try:
                decode_data_uri(payload.get("image"), tmpdir, "image.bin",
                                MAX_IMAGE_BYTES)
                decode_data_uri(payload.get("mask"), tmpdir, "mask.bin",
                                MAX_MASK_BYTES)
                output_url = run_erase(token, payload["image"], payload["mask"])
            except ValueError as e:
                quota.refund(device_id)
                return self.send_json(502, {"error": str(e)})
            except Exception:
                quota.refund(device_id)
                return self.send_json(500, {"error": "Kesalahan server. Coba lagi nanti."})
            finally:
                for f in Path(tmpdir).glob("*"):
                    f.unlink(missing_ok=True)
                Path(tmpdir).rmdir()
            self.send_json(200, {
                "output_url": output_url,
                "quota_remaining": quota.remaining(device_id),
            })

    return Handler


def main():
    token = env("REPLICATE_API_TOKEN")
    if not token:
        # Tetap jalan supaya hosting bisa di-deploy & /health dicek dulu
        # sebelum pemilik memutuskan soal akun/saldo AI. /erase menolak
        # dengan 503 selama token kosong.
        print("PERINGATAN: REPLICATE_API_TOKEN belum diisi; "
              "/health jalan, /erase menolak.", flush=True)
    port = env_int("PORT", 8080)
    quota = Quota(
        env("QUOTA_FILE", "quota.json"),
        env_int("DAILY_QUOTA", 5),
        env_int("GLOBAL_DAILY_CAP", 200),
    )
    limiter = RateLimiter(env_int("RATE_LIMIT_PER_MIN", 10))
    server = ThreadingHTTPServer(
        ("0.0.0.0", port),
        make_handler(token, quota, env("APP_SHARED_SECRET"), limiter),
    )
    server.daemon_threads = True
    print(f"Object Eraser backend jalan di port {port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
