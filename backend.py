from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import chromadb
import mysql.connector
import os
import zipfile
import io
import json
import torch
from PIL import Image
from transformers import AutoProcessor, CLIPModel

from tile_auto_metadata import analyze_tile_image

model = None
processor = None
chroma_client = None
collection = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, processor, chroma_client, collection
    model_name = os.environ.get("CLIP_MODEL", "openai/clip-vit-base-patch32")
    model = CLIPModel.from_pretrained(model_name)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_name)
    chroma_client = chromadb.HttpClient(
        host=os.environ.get("CHROMA_HOST", "chroma"),
        port=int(os.environ.get("CHROMA_PORT", "8000")),
    )
    collection = chroma_client.get_or_create_collection(
        name=os.environ.get("CHROMA_COLLECTION", "tile_images")
    )
    yield


app = FastAPI(lifespan=lifespan)

origins = [
    "http://localhost:80",  # Frontend
    "http://127.0.0.1:80",
    "http://localhost",  # Frontend dev
    "http://127.0.0.1",
]

# Apply CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_or_create_glaze_type_id(cursor, glaze_type_name):
    """Get existing or create new glaze type and return its ID"""
    if not glaze_type_name:
        return None
    
    # Check if glaze type exists
    cursor.execute("SELECT ID FROM glazetype WHERE Name = %s", (glaze_type_name,))
    result = cursor.fetchone()
    if result:
        return result[0]
    
    # Create new glaze type
    cursor.execute("INSERT INTO glazetype (Name) VALUES (%s)", (glaze_type_name,))
    return cursor.lastrowid

def get_or_create_surface_condition_id(cursor, surface_condition_name):
    """Get existing or create new surface condition and return its ID"""
    if not surface_condition_name:
        return None
    
    # Check if surface condition exists
    cursor.execute("SELECT ID FROM surfacecondition WHERE Name = %s", (surface_condition_name,))
    result = cursor.fetchone()
    if result:
        return result[0]
    
    # Create new surface condition
    cursor.execute("INSERT INTO surfacecondition (Name) VALUES (%s)", (surface_condition_name,))
    return cursor.lastrowid

def ensure_auto_metadata_columns(cursor):
    """Keep older local databases compatible with the automated scanner."""
    cursor.execute("ALTER TABLE testpiece ADD COLUMN IF NOT EXISTS AutoTags MEDIUMTEXT DEFAULT NULL")
    cursor.execute("ALTER TABLE testpiece ADD COLUMN IF NOT EXISTS AutoKeywords MEDIUMTEXT DEFAULT NULL")
    cursor.execute("ALTER TABLE testpiece ADD COLUMN IF NOT EXISTS PrimaryColor VARCHAR(32) DEFAULT NULL")
    cursor.execute("ALTER TABLE testpiece ADD COLUMN IF NOT EXISTS DominantColors MEDIUMTEXT DEFAULT NULL")
    cursor.execute("ALTER TABLE testpiece ADD COLUMN IF NOT EXISTS ColorProfile MEDIUMTEXT DEFAULT NULL")


def json_text_or_none(value):
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def connect_db():
    return mysql.connector.connect(
        host=os.environ.get("DB_HOST", "tile-db"),
        port=int(os.environ.get("DB_PORT", "3306")),
        user=os.environ.get("DB_USER", "ceramadmin"),
        password=os.environ.get("DB_PASSWORD", "glazed-dev-password"),
        database=os.environ.get("DB_NAME", os.environ.get("MYSQL_DATABASE", "tilearchive")),
        charset='utf8mb4'
    )


def image_embedding(image_blob):
    if not image_blob:
        return None

    with Image.open(io.BytesIO(image_blob)) as opened:
        image = opened.convert("RGB")
    inputs = processor(images=image, return_tensors="pt")

    with torch.inference_mode():
        features = model.get_image_features(**inputs)
        if not torch.is_tensor(features):
            features = features.pooler_output
        features = torch.nn.functional.normalize(features, p=2, dim=1)

    return features.squeeze(0).detach().cpu().numpy().tolist()


def index_tile_image(tile_id, image_blob):
    embedding = image_embedding(image_blob)
    if embedding is None:
        return

    collection.upsert(
        ids=[str(tile_id)],
        embeddings=[embedding],
        metadatas=[{"tile_id": str(tile_id)}],
    )


def ensure_existing_images_indexed():
    indexed_count = collection.count()
    if indexed_count > 0:
        return indexed_count

    conn = connect_db()
    cursor = conn.cursor()
    cursor.execute("SELECT ID, Image FROM testpiece WHERE Image IS NOT NULL")
    rows = cursor.fetchall()
    cursor.close()
    conn.close()

    for tile_id, image_blob in rows:
        index_tile_image(tile_id, image_blob)

    return collection.count()


def insert_data(data, image_data_dict):
    conn = connect_db()
    cursor = conn.cursor()
    ensure_auto_metadata_columns(cursor)
    image_ids = {}
    
    for item in data:
        ann = item.get('annotation', {})
        image_path = item.get('imageUrl', '')
        image_blob = image_data_dict.get(image_path)
        auto_metadata = analyze_tile_image(image_blob, ann)
        auto_tags = ann.get('AutoTags') or ', '.join(auto_metadata.get('tags', []))
        auto_keywords = ann.get('AutoKeywords') or auto_metadata.get('keywords', '')
        primary_color = (ann.get('PrimaryColor') or auto_metadata.get('primaryColor') or '').strip() or None
        dominant_colors = json_text_or_none(ann.get('DominantColors') or auto_metadata.get('dominantColors'))
        color_profile = json_text_or_none(ann.get('ColorProfile') or auto_metadata.get('colorProfile'))
        
        # Handle GlazeType - convert name to ID
        glaze_type_name = ann.get('GlazeType', '').strip()
        glaze_type_id = get_or_create_glaze_type_id(cursor, glaze_type_name) if glaze_type_name else None
        
        # Handle SurfaceCondition - convert name to ID  
        surface_condition_name = ann.get('SurfaceCondition', '').strip()
        surface_condition_id = get_or_create_surface_condition_id(cursor, surface_condition_name) if surface_condition_name else None
        
        # Get firing temperature, handle 0 as None
        firing_temp = ann.get('FiringTemperature')
        if firing_temp == 0:
            firing_temp = None
            
        cursor.execute("""
            INSERT INTO testpiece (
                BoardID,
                Image,
                Color_L,
                Color_A,
                Color_B,
                PrimaryColor,
                DominantColors,
                ColorProfile,
                GlazeTypeID,
                FiringTemperature,
                ChemicalComposition,
                FiringType,
                SoilType,
                SurfaceConditionID,
                AutoTags,
                AutoKeywords
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            1,  # Default BoardID
            image_blob,
            ann.get('ColorL'),
            ann.get('ColorA'),
            ann.get('ColorB'),
            primary_color,
            dominant_colors,
            color_profile,
            glaze_type_id,
            firing_temp,
            ann.get('ChemicalComposition'),
            ann.get('FiringType'),
            ann.get('SoilType'),
            surface_condition_id,
            auto_tags,
            auto_keywords
        ))
        image_ids[cursor.lastrowid] = image_blob
        
    conn.commit()
    cursor.close()
    conn.close()
    return image_ids

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image_data_dict = {}
        with zipfile.ZipFile(io.BytesIO(contents)) as z:
            for name in z.namelist():
                if name.endswith('annotations.json'):
                    annotations_json = z.read(name)
                    annotations = json.loads(annotations_json)
                    folder = '/'.join(name.split('/')[:-1])
                    for item in annotations:
                        img_path = item.get('imageUrl')
                        if img_path:
                            full_img_path = f"{folder}/{img_path}" if folder else img_path
                            try:
                                image_data_dict[img_path] = z.read(full_img_path)
                            except KeyError:
                                print(f"Warning: Image file {full_img_path} not found in zip")
                                image_data_dict[img_path] = None
                    image_ids = insert_data(annotations, image_data_dict)
                    for image_id, image_blob in image_ids.items():
                        index_tile_image(image_id, image_blob)
        return {"status": "success", "message": "Data uploaded successfully"}
    except Exception as e:
        return {"status": "error", "message": f"Upload failed: {str(e)}"}


@app.post("/search/image")
async def search_image(file: UploadFile = File(...)):
    try:
        indexed_count = ensure_existing_images_indexed()
        if indexed_count == 0:
            return {"status": "error", "message": "No indexed tile images found. Upload tiles first."}

        contents = await file.read()
        embedding = image_embedding(contents)
        if embedding is None:
            return {"status": "error", "message": "No image was provided."}

        top_k = max(1, min(int(os.environ.get("IMAGE_SEARCH_TOP_K", "10")), indexed_count))
        results = collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
        )

        matches = []
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        for tile_id, score in zip(ids, distances):
            matches.append({
                "tile_id": str(tile_id),
                "score": float(score),
            })

        return {"status": "success", "matches": matches}
    except Exception as e:
        return {"status": "error", "message": f"Search failed: {str(e)}"}
