# app.py
import gradio as gr
import os, io, numpy as np
from PIL import Image
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

# 모델 초기화 (자동으로 GPU 사용 가능하면 사용)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mtcnn = MTCNN(image_size=160, margin=20, device=device, min_face_size=40)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

EMB_DIR = "embeddings"
os.makedirs(EMB_DIR, exist_ok=True)
THRESHOLD = 0.9

def register(img: Image.Image, username: str):
    if img is None or username is None or username.strip()=="":
        return "Provide image and username"
    face = mtcnn(img)
    if face is None:
        return f"No face detected for {username}"
    with torch.no_grad():
        emb = resnet(face.unsqueeze(0).to(device)).cpu().numpy()[0]
    path = os.path.join(EMB_DIR, f"{username}_embeddings.npy")
    if os.path.exists(path):
        arr = np.load(path).tolist()
        arr.append(emb)
        np.save(path, np.array(arr))
    else:
        np.save(path, np.array([emb]))
    return f"Registered {username}"

def predict(img: Image.Image):
    if img is None:
        return {"status":"error","detail":"no input"}
    face = mtcnn(img)
    if face is None:
        return {"status":"no_face"}
    with torch.no_grad():
        emb = resnet(face.unsqueeze(0).to(device)).cpu().numpy()[0]
    best_user, best_dist = None, float('inf')
    for f in os.listdir(EMB_DIR):
        if not f.endswith("_embeddings.npy"): continue
        user = f.replace("_embeddings.npy","")
        user_embs = np.load(os.path.join(EMB_DIR,f))
        for ue in user_embs:
            d = np.linalg.norm(emb - ue)
            if d < best_dist:
                best_dist = d
                best_user = user
    if best_dist < THRESHOLD:
        return {"status":"accepted","user":best_user,"distance":float(best_dist)}
    else:
        return {"status":"unknown","distance":float(best_dist)}

# Gradio 인터페이스
reg = gr.Interface(fn=register,
                   inputs=[gr.Image(type="pil"), gr.Textbox(label="username")],
                   outputs="text",
                   title="Register User")

pred = gr.Interface(fn=predict,
                    inputs=gr.Image(type="pil"),
                    outputs="json",
                    title="Predict Face")

demo = gr.TabbedInterface([reg, pred], ["Register","Predict"])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
