import cv2
from ultralytics import YOLO

# 1. Muat model hasil training Anda
model = YOLO("best.pt")

# 2. Gunakan file video di folder proyek Anda
sumber_video = "parking_1920_1080_loop.mp4"
cap = cv2.VideoCapture(sumber_video)

# Warna kotak untuk masing-masing kelas (Format BGR: Blue, Green, Red)
WARNA_KELAS = {
    "empty": (0, 255, 0),        # Hijau untuk slot kosong
    "occupied": (0, 0, 255),     # Merah untuk slot terisi
    "moving_car": (0, 255, 255)  # Kuning untuk mobil melintas
}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        # Ulangi video otomatis saat durasi habis
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    # Ubah ukuran tampilan agar pas di layar laptop (dari 1920x1080 ke 1024x600)
    frame = cv2.resize(frame, (1024, 600))

    # 3. Jalankan deteksi real-time
    results = model.predict(frame, conf=0.45, verbose=False)

    # Penghitung jumlah objek per frame
    hitungan = {"empty": 0, "occupied": 0, "moving_car": 0}

    # 4. Gambar kotak deteksi dan hitung tiap kelas
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        nama_kelas = model.names[cls_id]
        conf = float(box.conf[0])

        if nama_kelas in hitungan:
            hitungan[nama_kelas] += 1

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        warna = WARNA_KELAS.get(nama_kelas, (255, 255, 255))

        # Gambar kotak pembatas & label
        cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 2)
        label = f"{nama_kelas} {conf:.2f}"
        cv2.putText(frame, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, warna, 1)

    # 5. Tampilkan panel informasi status parkir di pojok kiri atas
    total_slot = hitungan["empty"] + hitungan["occupied"]
    cv2.rectangle(frame, (15, 15), (330, 145), (0, 0, 0), -1)
    cv2.putText(frame, f"Total Slot Terpantau : {total_slot}", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Slot Kosong (Empty)  : {hitungan['empty']}", (25, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, f"Terisi (Occupied)    : {hitungan['occupied']}", (25, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(frame, f"Mobil Melintas       : {hitungan['moving_car']}", (25, 126), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Tampilkan jendela hasil
    cv2.imshow("Smart Parking Detection - Real-Time", frame)

    # Tekan tombol 'q' di keyboard untuk keluar
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()