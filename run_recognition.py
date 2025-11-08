import torch
import cv2
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Running on device: {device}')

mtcnn = MTCNN(
    image_size=160, margin=0, min_face_size=20,
    thresholds=[0.6, 0.7, 0.7], factor=0.709,
    device=device, keep_all=True 
)

# Inisialisasi Resnet (FaceNet)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

try:
    known_faces_data = torch.load('known_faces_data.pt')
    known_names = list(known_faces_data.keys())
    known_embeddings = torch.cat(list(known_faces_data.values())).to(device)
    
    labels = []
    for i, name in enumerate(known_names):
        labels.extend([i] * len(known_faces_data[name]))
    
    print('Known faces database loaded successfully.')
    print('Known names:', known_names)

except FileNotFoundError:
    print("Database 'known_faces_data.pt' not found. Please run '1_create_database.py' first.")
    exit()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

DISTANCE_THRESHOLD = 0.9

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame.")
        break
        
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    with torch.no_grad():
        boxes, probs = mtcnn.detect(img, landmarks=False)
        face_tensors = mtcnn(img)

    if face_tensors is not None:
        face_tensors = face_tensors.to(device)
        
        with torch.no_grad():
            embeddings_unknown = resnet(face_tensors)
        
        for i, emb_unknown in enumerate(embeddings_unknown):
            distances = (emb_unknown - known_embeddings).norm(dim=1)
            
            # Cari jarak minimum
            min_dist, min_idx = torch.min(distances, dim=0)
            
            # Dapatkan nama yang sesuai dari index
            min_dist_val = min_dist.item()
            label_idx = labels[min_idx.item()]
            
            # Tentukan nama berdasarkan threshold
            if min_dist_val < DISTANCE_THRESHOLD:
                name = known_names[label_idx]
            else:
                name = "Unknown"
                
            box = boxes[i]
            x1, y1, x2, y2 = [int(b) for b in box]
            
            # Tentukan warna (Hijau jika dikenal, Merah jika tidak)
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            
            # Gambar kotak
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Tulis nama dan jarak
            text = f"{name} ({min_dist_val:.2f})"
            cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Tampilkan frame
    cv2.imshow('Face Recognition', frame)
    
    # Keluar jika tombol 'q' ditekan
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()