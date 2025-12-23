# 🎤 Whisper API

API untuk Speech-to-Text menggunakan OpenAI Whisper model **large-v3** dengan akselerasi GPU (CUDA).

## ✨ Fitur

- 🚀 **FastAPI Backend** - API modern dan cepat
- 🎯 **Whisper large-v3** - Model terbesar dengan akurasi tertinggi
- ⚡ **GPU Acceleration** - Dukungan NVIDIA CUDA untuk kecepatan maksimal
- 📦 **Docker Ready** - Deploy mudah dengan Docker Compose
- 🔄 **Batch Processing** - Transkripsi multiple file sekaligus
- 🌍 **Multi-language** - Mendukung 100+ bahasa
- 📝 **Segments** - Detail timestamps untuk setiap kata

## 📋 Persyaratan

### GPU Deployment (Recommended)
- Docker dengan NVIDIA Container Toolkit
- NVIDIA GPU dengan minimal 10GB VRAM (untuk large-v3)
- NVIDIA Driver >= 525.60.13

### CPU Deployment (Fallback)
- Docker
- Minimal 16GB RAM

## 🚀 Quick Start

### 1. Clone Repository

```bash
git clone <repository-url>
cd whisper-api
```

### 2. Deploy dengan GPU

```bash
# Build dan jalankan dengan GPU
docker-compose up -d --build

# Lihat logs
docker-compose logs -f whisper-api
```

### 3. Deploy dengan CPU (Fallback)

```bash
# Jika tidak ada GPU
docker-compose -f docker-compose.cpu.yml up -d --build
```

## 📖 API Endpoints

### Health Check
```bash
GET /health
```

Response:
```json
{
  "status": "healthy",
  "model": "large-v3",
  "device": "cuda",
  "cuda_available": true,
  "gpu_name": "NVIDIA GeForce RTX 4090"
}
```

### Transcribe Audio
```bash
POST /transcribe
Content-Type: multipart/form-data

file: <audio_file>
language: "id" (optional, auto-detect if not specified)
task: "transcribe" (or "translate" to English)
include_segments: false
```

Response:
```json
{
  "text": "Hasil transkripsi audio...",
  "language": "id",
  "duration": 2.35,
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 2.5,
      "text": "Hasil transkripsi audio..."
    }
  ]
}
```

### Batch Transcribe
```bash
POST /transcribe/batch
Content-Type: multipart/form-data

files: <audio_file_1>
files: <audio_file_2>
language: "id" (optional)
task: "transcribe"
```

### List Available Models
```bash
GET /models
```

## 📝 Contoh Penggunaan

### cURL

```bash
# Single file transcription
curl -X POST "http://localhost:8000/transcribe" \
  -F "file=@audio.mp3" \
  -F "language=id"

# With segments
curl -X POST "http://localhost:8000/transcribe" \
  -F "file=@audio.mp3" \
  -F "include_segments=true"

# Translate to English
curl -X POST "http://localhost:8000/transcribe" \
  -F "file=@audio.mp3" \
  -F "task=translate"
```

### Python

```python
import requests

url = "http://localhost:8000/transcribe"

with open("audio.mp3", "rb") as f:
    response = requests.post(
        url,
        files={"file": f},
        data={"language": "id", "include_segments": True}
    )

result = response.json()
print(result["text"])
```

### JavaScript

```javascript
const formData = new FormData();
formData.append('file', audioFile);
formData.append('language', 'id');

const response = await fetch('http://localhost:8000/transcribe', {
  method: 'POST',
  body: formData
});

const result = await response.json();
console.log(result.text);
```

## 🔧 Konfigurasi

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `WHISPER_MODEL` | `large-v3` | Model Whisper yang digunakan |

### Model Options

| Model | Parameters | VRAM | Speed | Akurasi |
|-------|------------|------|-------|---------|
| tiny | 39M | ~1GB | ~32x | ⭐ |
| base | 74M | ~1GB | ~16x | ⭐⭐ |
| small | 244M | ~2GB | ~6x | ⭐⭐⭐ |
| medium | 769M | ~5GB | ~2x | ⭐⭐⭐⭐ |
| large-v3 | 1550M | ~10GB | ~1x | ⭐⭐⭐⭐⭐ |

## 📁 Format Audio yang Didukung

- MP3
- WAV
- M4A
- FLAC
- OGG
- WebM
- MP4

Maximum file size: **25MB**

## 🐳 Docker Commands

```bash
# Build image
docker-compose build

# Start service
docker-compose up -d

# View logs
docker-compose logs -f

# Stop service
docker-compose down

# Rebuild and restart
docker-compose up -d --build --force-recreate
```

## 📊 Performance

Dengan GPU (NVIDIA RTX 4090):
- Audio 1 menit: ~3-5 detik
- Audio 10 menit: ~30-50 detik

Dengan CPU:
- Audio 1 menit: ~60-120 detik
- Audio 10 menit: ~10-20 menit

## 🔍 Troubleshooting

### GPU tidak terdeteksi

1. Pastikan NVIDIA Container Toolkit terinstall:
```bash
# Ubuntu/Debian
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

2. Verifikasi GPU:
```bash
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

### Out of Memory

Jika VRAM tidak cukup, gunakan model yang lebih kecil:
```yaml
# docker-compose.yml
args:
  WHISPER_MODEL: medium  # atau small
```

## 📄 License

MIT License

## 🤝 Contributing

Pull requests are welcome!
