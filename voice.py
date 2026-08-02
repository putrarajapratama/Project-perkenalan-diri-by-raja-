import cv2
import mediapipe as mp
from gtts import gTTS
from playsound import playsound
import os
import threading # ⬅️ Import modul threading

# Inisialisasi MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

gesture_messages = {
    "ONE": "Halo!",
    "TWO": "Perkenalkan, saya Raja",
    "FIVE": "Terimakasih",
    "FIST": "Salam kenal"
}

last_gesture = None
TEMP_FILE = "output.mp3"   # simpan suara sementara

# --- FUNGSI BARU UNTUK TTS ASYNCHRONOUS ---
# Fungsi ini akan dijalankan di thread terpisah.
def speak_async(text):
    print(f"Memulai TTS untuk: {text}")
    try:
        # 1. GENERATE DAN SIMPAN MP3
        tts = gTTS(text=text, lang="id")
        tts.save(TEMP_FILE)

        # 2. PUTAR SUARA (FUNGSI playsound BLOCKING HANYA DI THREAD INI)
        playsound(TEMP_FILE)
        
        # 3. HAPUS FILE
        os.remove(TEMP_FILE)
        print(f"TTS selesai untuk: {text}")
    except Exception as e:
        print(f"Terjadi kesalahan pada TTS: {e}")
# ---------------------------------------------

def detect_gesture(hand_landmarks):
    finger_tips = [8, 12, 16, 20]
    thumb_tip = 4
    landmarks = hand_landmarks.landmark

    fingers = []
    # Mengambil status jari
    for tip in finger_tips:
        # Note: Asumsi kamera di-flip, jadi y koordinat yang lebih rendah berarti jari terangkat
        fingers.append(landmarks[tip].y < landmarks[tip - 2].y) 

    # Status jempol (thumb)
    thumb = landmarks[thumb_tip].x < landmarks[thumb_tip - 2].x # Asumsi jempol kiri terbuka

    # Logic Deteksi Gesture
    if fingers == [True, False, False, False]:
        return "ONE"
    elif fingers == [True, True, False, False]:
        return "TWO"
    elif all(fingers): # Memperbaiki logika FIVE: Semua jari True
        return "FIVE"
    # Memperbaiki logika FIST: Semua jari False, dan jempol dalam/tersembunyi
    elif not any(fingers) and landmarks[thumb_tip].x > landmarks[thumb_tip + 1].x: 
        return "FIST"
    else:
        return None

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    gesture = None
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Menggambar landmark untuk visualisasi
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Deteksi gesture
            gesture = detect_gesture(hand_landmarks)

    if gesture and gesture in gesture_messages:
        text = gesture_messages[gesture]

        # Menampilkan teks di frame
        cv2.putText(frame, text, (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3, cv2.LINE_AA)

        # Pemicu TTS hanya jika gesture berubah
        if gesture != last_gesture:
            # ⬅️ PERUBAHAN KRUSIAL: Panggil fungsi speak_async di thread baru
            threading.Thread(target=speak_async, args=(text,)).start()
            last_gesture = gesture

    cv2.imshow("Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC untuk keluar
        break

# Pastikan untuk membersihkan sumber daya saat keluar
cap.release()
cv2.destroyAllWindows()
