from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import chromadb
import hashlib
import mysql.connector
import os
import posixpath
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
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(512 * 1024 * 1024)))
MAX_TILE_IMAGE_BYTES = int(os.environ.get("MAX_TILE_IMAGE_BYTES", str(16 * 1024 * 1024 - 1)))
MAX_TILES_PER_UPLOAD = int(os.environ.get("MAX_TILES_PER_UPLOAD", "10000"))


class UploadValidationError(ValueError):
    pass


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
    allow_origin_regex=os.environ.get(
        "CORS_ORIGIN_REGEX",
        r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    ),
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
    cursor.execute("ALTER TABLE testpiece ADD COLUMN IF NOT EXISTS SourceHash CHAR(64) DEFAULT NULL")
    cursor.execute(
        "UPDATE testpiece SET SourceHash = SHA2(Image, 256) "
        "WHERE SourceHash IS NULL AND Image IS NOT NULL"
    )
    cursor.execute("SHOW INDEX FROM testpiece WHERE Key_name = 'idx_testpiece_sourcehash'")
    if cursor.fetchone() is None:
        cursor.execute("ALTER TABLE testpiece ADD INDEX idx_testpiece_sourcehash (SourceHash)")


def json_text_or_none(value):
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def normalized_archive_path(path):
    if not isinstance(path, str) or not path.strip():
        raise UploadValidationError("The export contains an empty file path.")

    path = path.replace("\\", "/")
    normalized = posixpath.normpath(path)
    if path.startswith("/") or normalized in ("", ".") or normalized.startswith("../"):
        raise UploadValidationError(f"Unsafe archive path: {path}")
    return normalized


def validate_tile_image(image_blob, source_path):
    if not image_blob:
        raise UploadValidationError(f"Tile image is empty: {source_path}")
    if len(image_blob) > MAX_TILE_IMAGE_BYTES:
        raise UploadValidationError(
            f"Tile image exceeds the {MAX_TILE_IMAGE_BYTES}-byte database limit: {source_path}"
        )

    try:
        with Image.open(io.BytesIO(image_blob)) as image:
            image.verify()
    except Exception as exc:
        raise UploadValidationError(f"Tile image is invalid: {source_path}") from exc


def parse_upload_archive(contents):
    if not contents:
        raise UploadValidationError("The uploaded export is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise UploadValidationError(
            f"The export exceeds the {MAX_UPLOAD_BYTES}-byte upload limit."
        )

    try:
        archive = zipfile.ZipFile(io.BytesIO(contents))
    except zipfile.BadZipFile as exc:
        raise UploadValidationError("The uploaded file is not a valid ZIP archive.") from exc

    with archive:
        members = {}
        for info in archive.infolist():
            if info.is_dir():
                continue
            normalized = normalized_archive_path(info.filename)
            if normalized in members:
                raise UploadValidationError(f"Duplicate file in export: {normalized}")
            members[normalized] = info

        annotation_paths = sorted(
            path for path in members if posixpath.basename(path) == "annotations.json"
        )
        if not annotation_paths:
            raise UploadValidationError("No annotations.json files were found in the export.")

        records = []
        seen_images = set()
        seen_hashes = set()
        for annotation_path in annotation_paths:
            try:
                annotations = json.loads(archive.read(members[annotation_path]))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise UploadValidationError(
                    f"Invalid annotation JSON: {annotation_path}"
                ) from exc

            if not isinstance(annotations, list):
                raise UploadValidationError(
                    f"Annotation data must be a list: {annotation_path}"
                )

            folder = posixpath.dirname(annotation_path)
            for position, item in enumerate(annotations, start=1):
                if not isinstance(item, dict):
                    raise UploadValidationError(
                        f"Annotation {position} is invalid in {annotation_path}."
                    )

                annotation = item.get("annotation")
                if not isinstance(annotation, dict):
                    raise UploadValidationError(
                        f"Annotation {position} has no metadata in {annotation_path}."
                    )

                image_path = item.get("imageUrl")
                if not isinstance(image_path, str) or not image_path.strip():
                    raise UploadValidationError(
                        f"Annotation {position} has no tile image in {annotation_path}."
                    )

                full_image_path = normalized_archive_path(
                    posixpath.join(folder, image_path)
                )
                folder_prefix = f"{folder}/" if folder else ""
                if folder_prefix and not full_image_path.startswith(folder_prefix):
                    raise UploadValidationError(
                        f"Tile image leaves its annotation folder: {image_path}"
                    )
                if full_image_path in seen_images:
                    raise UploadValidationError(
                        f"Tile image is referenced more than once: {full_image_path}"
                    )

                image_info = members.get(full_image_path)
                if image_info is None:
                    raise UploadValidationError(
                        f"Tile image is missing from the export: {full_image_path}"
                    )
                if image_info.file_size > MAX_TILE_IMAGE_BYTES:
                    raise UploadValidationError(
                        f"Tile image exceeds the database limit: {full_image_path}"
                    )

                image_blob = archive.read(image_info)
                validate_tile_image(image_blob, full_image_path)
                source_hash = hashlib.sha256(image_blob).hexdigest()
                if source_hash in seen_hashes:
                    raise UploadValidationError(
                        f"Duplicate tile image content in export: {full_image_path}"
                    )
                seen_images.add(full_image_path)
                seen_hashes.add(source_hash)
                records.append(
                    {
                        "annotation": annotation,
                        "image_blob": image_blob,
                        "source_path": full_image_path,
                        "source_hash": source_hash,
                    }
                )

                if len(records) > MAX_TILES_PER_UPLOAD:
                    raise UploadValidationError(
                        f"The export contains more than {MAX_TILES_PER_UPLOAD} tiles."
                    )

        if not records:
            raise UploadValidationError("The export contains no tile annotations.")

        return records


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


def insert_data(records):
    conn = connect_db()
    cursor = conn.cursor()
    image_rows = []
    created_count = 0
    updated_count = 0

    try:
        ensure_auto_metadata_columns(cursor)
        conn.commit()

        for record in records:
            ann = record["annotation"]
            image_blob = record["image_blob"]
            source_hash = record["source_hash"]
            auto_metadata = analyze_tile_image(image_blob, ann)
            auto_tags = ann.get('AutoTags') or ', '.join(auto_metadata.get('tags', []))
            auto_keywords = ann.get('AutoKeywords') or auto_metadata.get('keywords', '')
            primary_color = (ann.get('PrimaryColor') or auto_metadata.get('primaryColor') or '').strip() or None
            dominant_colors = json_text_or_none(ann.get('DominantColors') or auto_metadata.get('dominantColors'))
            color_profile = json_text_or_none(ann.get('ColorProfile') or auto_metadata.get('colorProfile'))

            glaze_type_name = str(ann.get('GlazeType') or '').strip()
            glaze_type_id = get_or_create_glaze_type_id(cursor, glaze_type_name) if glaze_type_name else None

            surface_condition_name = str(ann.get('SurfaceCondition') or '').strip()
            surface_condition_id = (
                get_or_create_surface_condition_id(cursor, surface_condition_name)
                if surface_condition_name else None
            )

            firing_temp = ann.get('FiringTemperature')
            if firing_temp in (0, "", None):
                firing_temp = None

            values = (
                1,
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
                auto_keywords,
                source_hash,
            )

            cursor.execute(
                "SELECT ID FROM testpiece WHERE SourceHash = %s ORDER BY ID LIMIT 1",
                (source_hash,),
            )
            existing = cursor.fetchone()
            if existing:
                tile_id = existing[0]
                cursor.execute("""
                    UPDATE testpiece SET
                        BoardID = %s,
                        Image = %s,
                        Color_L = %s,
                        Color_A = %s,
                        Color_B = %s,
                        PrimaryColor = %s,
                        DominantColors = %s,
                        ColorProfile = %s,
                        GlazeTypeID = %s,
                        FiringTemperature = %s,
                        ChemicalComposition = %s,
                        FiringType = %s,
                        SoilType = %s,
                        SurfaceConditionID = %s,
                        AutoTags = %s,
                        AutoKeywords = %s,
                        SourceHash = %s
                    WHERE ID = %s
                """, values + (tile_id,))
                updated_count += 1
            else:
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
                        AutoKeywords,
                        SourceHash
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s, %s, %s
                    )
                """, values)
                tile_id = cursor.lastrowid
                created_count += 1

            image_rows.append((tile_id, image_blob))

        conn.commit()
        return {
            "images": image_rows,
            "created": created_count,
            "updated": updated_count,
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        records = parse_upload_archive(contents)
        import_result = insert_data(records)

        indexed_count = 0
        index_warnings = []
        for image_id, image_blob in import_result["images"]:
            try:
                index_tile_image(image_id, image_blob)
                indexed_count += 1
            except Exception as exc:
                index_warnings.append(
                    f"Tile {image_id} was stored but could not be indexed: {str(exc)}"
                )

        return {
            "status": "success",
            "message": (
                f"Imported {len(records)} tiles "
                f"({import_result['created']} new, {import_result['updated']} updated)."
            ),
            "imported": len(records),
            "created": import_result["created"],
            "updated": import_result["updated"],
            "indexed": indexed_count,
            "warnings": index_warnings,
        }
    except UploadValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}") from e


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
