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
