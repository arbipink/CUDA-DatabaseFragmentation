# Database log jaringan (Podman)

Stack Compose ini menjalankan PostgreSQL 16 dengan satu server utama yang dapat
menerima penulisan dan satu replika fisik melalui streaming. Dataset log logis
`network_log` dipecah secara vertikal ke tabel `network_log_identity` dan
`network_log_activity`. View `network_log` menggabungkan kembali kolom-kolomnya
sehingga dapat dibaca sebagai satu tabel logis. Streaming WAL mereplikasi kedua
fragmen beserta view ke server replika.

Skrip inisialisasi membuat tepat 6.000 data sintetis deterministik: masing-masing
1.500 untuk kategori `normal`, `ddos`, `bruteforce`, dan `exploit`.

## Persyaratan

- Podman
- Penyedia Compose yang terkonfigurasi untuk `podman compose` (misalnya,
  `podman-compose` atau Docker Compose)

## Menjalankan

Jalankan perintah berikut dari direktori ini:

```sh
podman compose up -d
```

Saat pertama kali dijalankan, image PostgreSQL akan diunduh, server utama
diinisialisasi, skema dan data contoh dimuat, lalu pencadangan dasar dibuat
untuk menyiapkan replika. Mount file konfigurasi memakai opsi relabel `:Z`
agar Podman dengan SELinux dapat membacanya. Proses mungkin memerlukan waktu
lebih lama saat data contoh dan pencadangan dasar sedang dibuat. Periksa status
dan log dengan:

```sh
podman compose ps
podman compose logs -f postgres-primary postgres-replica
```

## Memeriksa data contoh dan replikasi

Jalankan kueri berikut untuk memeriksa dataset logis yang telah digabungkan di
server utama:

```sh
podman compose exec postgres-primary \
  psql -U app -d network_logs -c \
  "SELECT category, count(*) FROM network_log GROUP BY category ORDER BY category;"
```

Hasilnya seharusnya menampilkan 1.500 baris untuk setiap kategori. Periksa
status replikasi fisik di server utama:

```sh
podman compose exec postgres-primary \
  psql -U app -d network_logs -c \
  "SELECT application_name, state, sync_state FROM pg_stat_replication;"
```

Replika hanya dapat dibaca dan tersedia pada port host `5433`; server utama
tersedia pada port `5432`. Contoh untuk membaca dari replika:

```sh
podman compose exec postgres-replica \
  psql -U app -d network_logs -c "SELECT count(*) FROM network_log;"
```

## Menghentikan dan mengatur ulang

Hentikan container tanpa menghapus data:

```sh
podman compose down
```

Untuk menghapus kedua volume data PostgreSQL agar data contoh dibuat ulang saat
stack dijalankan lagi (tindakan ini menghapus data database secara permanen):

```sh
podman compose down -v
```

## Kredensial dan konfigurasi

File `.env` lokal berisi kredensial database dan replikasi. Kredensial contoh ini
hanya ditujukan untuk pengembangan lokal; ganti sebelum stack digunakan di
lingkungan bersama atau diekspos ke jaringan. Saat inisialisasi pertama server
utama, `init.sql` membuat akun replikasi menggunakan nilai
`REPLICATION_PASSWORD`. Jika volume server utama sudah berisi database,
mengubah `.env` tidak akan mengubah akun database yang sudah ada. Hapus volume
hanya jika memang ingin membuat ulang database dari awal.

## Latihan CUDA: klasifikasi log dengan Tabular MLP

File `mlp_cuda.cu` berisi contoh MLP tabular yang dilatih menggunakan GPU CUDA dan
membaca data langsung dari view PostgreSQL `network_log`. Program mengambil
`destination_port`, `bytes_sent`, dan `protocol` sebagai tiga fitur input; kolom
`category` menjadi label empat kelas (`normal`, `ddos`, `bruteforce`, `exploit`).
Kolom `message` dan label tidak dipakai sebagai fitur. Data diacak dengan seed
tetap, lalu dibagi 80% untuk training dan 20% untuk evaluasi. MLP memiliki bentuk
`3 -> 16 -> 12 -> 4`, menggunakan ReLU, softmax, cross-entropy, dan mini-batch
SGD. Kernel CUDA menghitung gradien per baris data dan mengaplikasikan update
bobot.

Dataset `init.sql` sengaja sederhana dan deterministik: `destination_port`
berkaitan langsung dengan kategori. Jadi latihan ini mengajarkan alur kerja MLP
serta integrasi CUDA/PostgreSQL, bukan mengukur kemampuan model mendeteksi
serangan pada data jaringan dunia nyata. Akurasi yang tinggi pada data ini tidak
berarti model siap digunakan untuk keamanan produksi.

### Persyaratan

Di mesin yang menjalankan latihan:

- GPU NVIDIA dengan driver yang kompatibel dengan CUDA Toolkit.
- CUDA Toolkit (`nvcc`), C++ compiler, dan `pkg-config`.
- Header/library PostgreSQL `libpq` (misalnya paket `libpq-dev` di Ubuntu).
- Header/library NVML dari driver NVIDIA (misalnya paket `libnvidia-ml-dev` di Ubuntu)
  untuk membaca utilisasi GPU.
- PostgreSQL dari Compose di atas sudah berjalan dan data `network_log` sudah ada.

Contoh instalasi dependensi di Ubuntu (driver dan CUDA Toolkit perlu dipasang
sesuai panduan NVIDIA untuk GPU/versi Ubuntu yang digunakan):

```sh
sudo apt update
sudo apt install build-essential pkg-config libpq-dev libnvidia-ml-dev
```

### Build dan jalankan

1. Jalankan database dari direktori proyek, dengan `.env` yang sudah diisi
   `POSTGRES_PASSWORD` dan `REPLICATION_PASSWORD`:

   ```sh
   podman compose up -d postgres-primary
   ```

   Tunggu sampai database siap. Cek dengan `podman compose ps` atau:

   ```sh
   podman compose exec postgres-primary pg_isready -U app -d network_logs
   ```

2. Pastikan `nvcc` dan `pkg-config` dapat ditemukan, lalu build dari direktori
   proyek:

   ```sh
   nvcc -O2 -std=c++17 -Xcompiler=-pthread $(pkg-config --cflags libpq) mlp_cuda.cu -o mlp_cuda $(pkg-config --libs libpq) -lnvidia-ml
   ```

3. Atur koneksi ke PostgreSQL. Contoh ini menganggap nilai password sama dengan
   `POSTGRES_PASSWORD` di `.env`; ganti placeholder dengan password lokal Anda:

   ```sh
   export PGHOST=127.0.0.1
   export PGPORT=5432
   export PGDATABASE=network_logs
   export PGUSER=app
   export PGPASSWORD='password-lokal-anda'
   ```

4. Jalankan program:

   ```sh
   ./mlp_cuda
   ```
