import cv2
import mediapipe as mp
import time
from statistics import median

# Dummy alert system (for PC)
class DummyAlert:
    def on(self):
        print("ALERT ON!")
    def off(self):
        print("ALERT OFF!")

buzzer = DummyAlert()
vibrator = DummyAlert()

# -----------------------------
# MEDIAPIPE INITIALISATION
# -----------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.4,
    min_tracking_confidence=0.4
)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

def eye_aspect_ratio(landmarks, eye_indices):
    def dist(a, b):
        return ((a.x - b.x)**2 + (a.y - b.y)**2)**0.5

    p1 = landmarks[eye_indices[0]]
    p2 = landmarks[eye_indices[1]]
    p3 = landmarks[eye_indices[2]]
    p4 = landmarks[eye_indices[3]]
    p5 = landmarks[eye_indices[4]]
    p6 = landmarks[eye_indices[5]]

    vertical = dist(p2, p6) + dist(p3, p5)
    horizontal = 2 * dist(p1, p4)
    return vertical / horizontal

def calibrate(cap, seconds=5):
    print("\n Calibration... look at the camera.")
    values = []
    start = time.time()

    while time.time() - start < seconds:
        ret, frame = cap.read()
        if not ret: 
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

        if result.multi_face_landmarks:
            face = result.multi_face_landmarks[0].landmark
            left_ear = eye_aspect_ratio(face, LEFT_EYE)
            right_ear = eye_aspect_ratio(face, RIGHT_EYE)
            values.append((left_ear + right_ear) / 2)

    threshold = median(values) * 0.75
    print(f" EAR threshold = {threshold:.3f}")
    return threshold

cap = cv2.VideoCapture(0)
THRESHOLD = calibrate(cap, seconds=6)
FATIGUE_FRAMES = 70
counter = 0

print("\n System running... Press Q to quit.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        face = results.multi_face_landmarks[0].landmark
        left_ear = eye_aspect_ratio(face, LEFT_EYE)
        right_ear = eye_aspect_ratio(face, RIGHT_EYE)
        ear = (left_ear + right_ear) / 2

        if ear < THRESHOLD:
            counter += 1
        else:
            counter = 0

        if counter > FATIGUE_FRAMES:
            print(" FATIGUE DETECTED!")
            buzzer.on()
            vibrator.on()
            time.sleep(1)
            buzzer.off()
            vibrator.off()
            counter = 0

    cv2.putText(frame, f"EAR: {ear:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Driver Monitor", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
