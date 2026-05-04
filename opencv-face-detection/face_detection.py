import cv2

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Load image
img = cv2.imread('test.jpg')

if img is None:
    print("Error: Image not loaded")
    exit()

# Resize FIRST (important 🔥)
height, width = img.shape[:2]
img = cv2.resize(img, (width // 2, height // 2))

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Detect faces (tuned a bit better)
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

print("Faces detected:", len(faces))

# Draw rectangle
for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)

# Show result
cv2.imshow("Face Detection", img)

cv2.waitKey(0)
cv2.destroyAllWindows()