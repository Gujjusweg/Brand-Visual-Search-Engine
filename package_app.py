import os
import shutil
from PIL import Image, ImageDraw

DIST_DIR = "Brand_Visual_Search_App"

def create_placeholder_image(filepath, color, text):
    img = Image.new("RGB", (300, 300), color=color)
    draw = ImageDraw.Draw(img)
    if text == "Boot":
        draw.rectangle([100, 50, 200, 250], fill="black" if color != "black" else "white")
    elif text == "Jacket":
        draw.ellipse([50, 100, 250, 200], fill="blue" if color != "blue" else "white")
    else:
        draw.polygon([(150, 50), (50, 250), (250, 250)], fill="yellow")
    img.save(filepath)

print(f"📦 Packaging application into '{DIST_DIR}/'...")

if os.path.exists(DIST_DIR):
    shutil.rmtree(DIST_DIR)
os.makedirs(DIST_DIR)
os.makedirs(os.path.join(DIST_DIR, "catalog"))

create_placeholder_image(f"{DIST_DIR}/catalog/black_leather_boots.jpg", "darkslategrey", "Boot")
create_placeholder_image(f"{DIST_DIR}/catalog/blue_denim_jacket.jpg", "royalblue", "Jacket")
create_placeholder_image(f"{DIST_DIR}/catalog/yellow_backpack.jpg", "gold", "Backpack")

app_code = """import streamlit as st
import os
import glob
import torch
from PIL import Image
import faiss
import numpy as np
from transformers import CLIPProcessor, CLIPModel

st.set_page_config(page_title="Brand Visual Search", layout="wide")
st.title("🔍 Brand Visual Search Engine")
st.write("Upload an image to scan the product database for visual matches.")

CATALOG_DIR = "catalog"
INDEX_FILENAME = "brand_catalog.index"
os.makedirs(CATALOG_DIR, exist_ok=True)

@st.cache_resource
def load_clip_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return model, processor, device

model, processor, device = load_clip_model()

def get_image_embedding(image):
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
    return image_features.cpu().numpy().flatten()

def get_catalog_images():
    extensions = ["*.jpg", "*.jpeg", "*.png"]
    paths = []
    for ext in extensions:
        paths.extend(glob.glob(os.path.join(CATALOG_DIR, ext)))
    return sorted(paths)

with st.sidebar:
    st.header("📦 Catalog Database")
    catalog_files = get_catalog_images()
    st.write(f"Total items in catalog: **{len(catalog_files)}**")
    
    if st.button("🔄 Rebuild Search Index"):
        if not catalog_files:
            st.error("Add images to the 'catalog/' folder!")
        else:
            with st.spinner("Analyzing catalog... This takes a moment."):
                embeddings = []
                for path in catalog_files:
                    img = Image.open(path).convert("RGB")
                    embeddings.append(get_image_embedding(img))
                index = faiss.IndexFlatIP(512)
                index.add(np.vstack(embeddings).astype('float32'))
                faiss.write_index(index, INDEX_FILENAME)
                st.success("Index built! You can now search.")

uploaded_file = st.file_uploader("Upload a query image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    query_image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Your Upload")
        st.image(query_image, use_container_width=True)
        
    with col2:
        st.subheader("Matching Results")
        if not os.path.exists(INDEX_FILENAME) or not catalog_files:
            st.warning("👈 Please click 'Rebuild Search Index' in the sidebar first!")
        else:
            index = faiss.read_index(INDEX_FILENAME)
            query_vector = get_image_embedding(query_image).astype('float32').reshape(1, -1)
            k = min(3, len(catalog_files))
            similarities, indices = index.search(query_vector, k)
            
            result_cols = st.columns(k)
            for i, (score, idx) in enumerate(zip(similarities[0], indices[0])):
                if idx != -1:
                    with result_cols[i]:
                        match_path = catalog_files[idx]
                        st.image(Image.open(match_path), use_container_width=True)
                        st.caption(f"**Rank {i+1}** | Score: `{score:.4f}`")
"""
with open(os.path.join(DIST_DIR, "app.py"), "w") as f:
    f.write(app_code)

requirements = """streamlit
transformers
torch
torchvision
pillow
faiss-cpu
"""
with open(os.path.join(DIST_DIR, "requirements.txt"), "w") as f:
    f.write(requirements)

readme = """# Brand Visual Search Engine

1. Open your terminal.
2. Navigate to this folder: cd path/to/Brand_Visual_Search_App
3. Create a virtual environment: python3 -m venv env && source env/bin/activate
4. Install libraries: pip install -r requirements.txt
5. Run the app: streamlit run app.py
"""
with open(os.path.join(DIST_DIR, "README.txt"), "w") as f:
    f.write(readme)

print(f"✅ Success! Your shareable folder '{DIST_DIR}' is ready.")
