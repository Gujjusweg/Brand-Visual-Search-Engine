import os
from PIL import Image, ImageDraw

def create_placeholder_image(filename, color, text):
    """Generates a simple colorful square with text to act as a mock product image."""
    img = Image.new("RGB", (300, 300), color=color)
    draw = ImageDraw.Draw(img)
    if text == "Boot":
        draw.rectangle([100, 50, 200, 250], fill="black" if color != "black" else "white")
    elif text == "Jacket":
        draw.ellipse([50, 100, 250, 200], fill="blue" if color != "blue" else "white")
    else:
        draw.polygon([(150, 50), (50, 250), (250, 250)], fill="yellow")
        
    img.save(filename)
    print(f"Created placeholder: {filename}")

os.makedirs("catalog", exist_ok=True)
os.makedirs("user_uploads", exist_ok=True)

print("Generating mock catalog images...")
create_placeholder_image("catalog/black_leather_boots.jpg", "darkslategrey", "Boot")
create_placeholder_image("catalog/blue_denim_jacket.jpg", "royalblue", "Jacket")
create_placeholder_image("catalog/yellow_backpack.jpg", "gold", "Backpack")

print("\nGenerating mock user upload...")
create_placeholder_image("user_uploads/user_query_boot.jpg", "black", "Boot")

app_code = """import os
import glob
import torch
from PIL import Image
import faiss
import numpy as np
from transformers import CLIPProcessor, CLIPModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE.upper()}")

CATALOG_DIR = "catalog"
UPLOAD_DIR = "user_uploads"
INDEX_FILENAME = "brand_catalog.index"

print("Loading OpenAI CLIP model...")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def get_image_embedding(image_path):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
    return image_features.cpu().numpy().flatten()

def build_catalog_index():
    supported_extensions = ["*.jpg", "*.jpeg", "*.png"]
    image_paths = []
    for ext in supported_extensions:
        image_paths.extend(glob.glob(os.path.join(CATALOG_DIR, ext)))
    
    if not image_paths:
        print("No images found in catalog.")
        return None, []

    print(f"Indexing {len(image_paths)} images...")
    embeddings = []
    valid_paths = []
    
    for path in image_paths:
        print(f"-> Embedding: {os.path.basename(path)}")
        embeddings.append(get_image_embedding(path))
        valid_paths.append(path)

    index = faiss.IndexFlatIP(512)
    index.add(np.vstack(embeddings).astype('float32'))
    faiss.write_index(index, INDEX_FILENAME)
    return index, valid_paths

if __name__ == "__main__":
    if os.path.exists(INDEX_FILENAME):
        print("Loading existing index...")
        index = faiss.read_index(INDEX_FILENAME)
        catalog_paths = []
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            catalog_paths.extend(glob.glob(os.path.join(CATALOG_DIR, ext)))
    else:
        index, catalog_paths = build_catalog_index()
        
    test_uploads = os.listdir(UPLOAD_DIR)
    if test_uploads and index:
        query_path = os.path.join(UPLOAD_DIR, test_uploads[0])
        print(f"\\n🔍 Searching for matches to: {query_path}")
        query_vector = get_image_embedding(query_path).astype('float32').reshape(1, -1)
        
        similarities, indices = index.search(query_vector, 3)
        print("\\n--- Search Results ---")
        for score, idx in zip(similarities[0], indices[0]):
            if idx != -1:
                print(f"Match: {catalog_paths[idx]} | Similarity: {score:.4f}")
"""

with open("app.py", "w") as f:
    f.write(app_code)

print("\n✅ Everything is set up! 'app.py' has been generated and images are ready.")
print("Type 'python3 app.py' to run your visual search engine!")
