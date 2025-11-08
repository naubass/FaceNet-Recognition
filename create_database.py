import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image
import os

# Tentukan device yang digunakan
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Running on device: {device}')

mtcnn = MTCNN(
    image_size=160, margin=0, min_face_size=20,
    thresholds=[0.6, 0.7, 0.7], factor=0.709,
    device=device
)

resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# Path ke folder dataset Anda
dataset_folder = 'database/'

known_faces_data = {}

# Iterasi melalui setiap sub-folder (setiap orang)
for person_name in os.listdir(dataset_folder):
    person_folder = os.path.join(dataset_folder, person_name)
    
    # Pastikan itu adalah direktori
    if not os.path.isdir(person_folder):
        continue
        
    print(f'Processing images for: {person_name}')
    embeddings_list = []
    
    # Iterasi melalui setiap gambar di dalam folder orang tersebut
    for image_name in os.listdir(person_folder):
        image_path = os.path.join(person_folder, image_name)
        
        try:
            img = Image.open(image_path).convert('RGB')
            face_tensor = mtcnn(img, save_path=None)
            
            if face_tensor is not None:
                with torch.no_grad(): 
                    embedding = resnet(face_tensor.to(device).unsqueeze(0))
                
                embeddings_list.append(embedding.detach().cpu())
            
        except Exception as e:
            print(f'Error processing image {image_path}: {e}')

    if embeddings_list:
        known_faces_data[person_name] = torch.cat(embeddings_list, dim=0)

# Simpan database embedding ke file
if known_faces_data:
    output_path = 'known_faces_data.pt'
    torch.save(known_faces_data, output_path)
    print(f'\nDatabase created successfully! Saved to {output_path}')
    print('Saved data contains names:', known_faces_data.keys())
else:
    print('No faces found or processed. Database not created.')