import argparse
import hashlib
import json
import logging
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


# =============================================================================
# CONFIGURACIÓN GENERAL
# =============================================================================

DEFAULT_MODEL = "BAAI/bge-m3"
DEFAULT_BATCH_SIZE = 32
DEFAULT_HOST = "localhost"
DEFAULT_PORT = 6333

REQUIRED_FIELDS = ["id", "text", "metadata"]


# =============================================================================
# LOGGING
# =============================================================================

def setup_logger(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"vectorizar_qdrant_{timestamp}.log"

    logger = logging.getLogger("vectorizar_qdrant")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.info(f"Log guardado en: {log_path}")
    return logger


# =============================================================================
# UTILIDADES
# =============================================================================

def clean_text(value):
    if value is None:
        return None

    value = str(value).strip()
    return value if value else None


def safe_collection_name(value: str) -> str:
    value = value.strip().replace(" ", "_")
    return "".join(ch for ch in value if ch.isalnum() or ch in "_-.") or "collection"


def calculate_file_hash(path: Path, chunk_size: int = 1024 * 1024) -> str:
    sha = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            sha.update(chunk)

    return sha.hexdigest()


def deterministic_uuid(original_id: str) -> str:
    """
    Qdrant acepta IDs enteros o UUID.
    Usamos UUID determinista para que el mismo documento genere siempre
    el mismo point_id, evitando duplicados si se reindexa.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, original_id))


def load_checkpoint(path: Path):
    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = path.with_suffix(path.suffix + ".tmp")

    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    tmp_path.replace(path)


def ask_confirmation(message: str) -> bool:
    print()
    print(message)
    answer = input("¿Quieres continuar igualmente? Escribe SI para continuar: ").strip()
    return answer == "SI"


# =============================================================================
# LECTURA Y VALIDACIÓN DEL JSONL
# =============================================================================

def iter_jsonl_documents(path: Path, start_after_valid_index: int = 0, limit=None):
    """
    Itera documentos válidos del JSONL.

    start_after_valid_index se refiere al número de documentos válidos ya
    procesados, no al número de línea física. Esto hace que --resume sea estable
    aunque haya líneas vacías.
    """
    valid_index = 0
    yielded = 0

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                continue

            if not is_valid_document_shape(doc):
                continue

            valid_index += 1

            if valid_index <= start_after_valid_index:
                continue

            yield valid_index, line_number, doc
            yielded += 1

            if limit is not None and yielded >= limit:
                break


def is_valid_document_shape(doc: dict) -> bool:
    if not isinstance(doc, dict):
        return False

    for field in REQUIRED_FIELDS:
        if field not in doc:
            return False

    if not clean_text(doc.get("id")):
        return False

    if not clean_text(doc.get("text")):
        return False

    if not isinstance(doc.get("metadata"), dict):
        return False

    return True


def validate_jsonl(path: Path, logger: logging.Logger, limit=None):
    logger.info("Validando JSONL completo...")

    total_lines = 0
    valid_docs = 0
    empty_lines = 0
    invalid_json = 0
    invalid_shape = 0
    duplicate_ids = 0
    seen_ids = set()
    duplicate_examples = []

    min_text_len = None
    max_text_len = 0
    total_text_len = 0

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            total_lines += 1
            line = line.strip()

            if not line:
                empty_lines += 1
                continue

            try:
                doc = json.loads(line)
            except json.JSONDecodeError as e:
                invalid_json += 1
                logger.warning(f"JSON inválido en línea {line_number}: {e}")
                continue

            if not is_valid_document_shape(doc):
                invalid_shape += 1
                logger.warning(
                    f"Documento con estructura inválida en línea {line_number}. "
                    f"Debe tener id, text no vacío y metadata tipo objeto."
                )
                continue

            original_id = clean_text(doc.get("id"))

            if original_id in seen_ids:
                duplicate_ids += 1
                if len(duplicate_examples) < 10:
                    duplicate_examples.append((line_number, original_id))
            else:
                seen_ids.add(original_id)

            text_len = len(clean_text(doc.get("text")) or "")
            min_text_len = text_len if min_text_len is None else min(min_text_len, text_len)
            max_text_len = max(max_text_len, text_len)
            total_text_len += text_len

            valid_docs += 1

            if limit is not None and valid_docs >= limit:
                break

    avg_text_len = total_text_len / valid_docs if valid_docs else 0

    result = {
        "total_lines": total_lines,
        "valid_docs": valid_docs,
        "empty_lines": empty_lines,
        "invalid_json": invalid_json,
        "invalid_shape": invalid_shape,
        "duplicate_ids": duplicate_ids,
        "duplicate_examples": duplicate_examples,
        "min_text_len": min_text_len or 0,
        "avg_text_len": avg_text_len,
        "max_text_len": max_text_len,
    }

    logger.info("Validación terminada.")
    logger.info(f"Líneas totales: {total_lines}")
    logger.info(f"Documentos válidos: {valid_docs}")
    logger.info(f"Líneas vacías: {empty_lines}")
    logger.info(f"JSON inválidos: {invalid_json}")
    logger.info(f"Documentos con estructura inválida: {invalid_shape}")
    logger.info(f"IDs duplicados: {duplicate_ids}")
    logger.info(
        f"Longitud texto | mínima: {result['min_text_len']} | "
        f"media: {avg_text_len:.2f} | máxima: {max_text_len}"
    )

    if duplicate_examples:
        logger.warning("Ejemplos de IDs duplicados:")
        for line_number, duplicated_id in duplicate_examples:
            logger.warning(f"- línea {line_number}: {duplicated_id}")

    return result


def abort_if_validation_failed(validation: dict, logger: logging.Logger) -> None:
    blocking_errors = (
        validation["invalid_json"]
        + validation["invalid_shape"]
        + validation["duplicate_ids"]
    )

    if validation["valid_docs"] == 0:
        logger.error("No hay documentos válidos para vectorizar.")
        raise SystemExit(1)

    if blocking_errors > 0:
        logger.error(
            "La validación ha encontrado errores bloqueantes. "
            "Corrige el JSONL antes de vectorizar."
        )
        raise SystemExit(1)


# =============================================================================
# QDRANT
# =============================================================================

def get_qdrant_client(host: str, port: int, logger: logging.Logger) -> QdrantClient:
    logger.info(f"Conectando con Qdrant en {host}:{port}...")
    client = QdrantClient(host=host, port=port)

    try:
        client.get_collections()
    except Exception as e:
        logger.error("No se pudo conectar con Qdrant.")
        logger.error(str(e))
        raise SystemExit(1)

    logger.info("Conexión con Qdrant correcta.")
    return client


def collection_exists(client: QdrantClient, collection_name: str) -> bool:
    collections = client.get_collections().collections
    return any(col.name == collection_name for col in collections)


def prepare_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
    recreate: bool,
    logger: logging.Logger,
) -> None:
    exists = collection_exists(client, collection_name)

    if exists and recreate:
        logger.info(f"Eliminando colección existente: {collection_name}")
        client.delete_collection(collection_name=collection_name)
        exists = False

    if not exists:
        logger.info(
            f"Creando colección {collection_name} con dimensión {vector_size} y distancia COSINE..."
        )
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )
        logger.info("Colección creada correctamente.")
    else:
        info = client.get_collection(collection_name=collection_name)
        existing_size = info.config.params.vectors.size

        if existing_size != vector_size:
            logger.error(
                f"La colección ya existe pero tiene dimensión {existing_size}, "
                f"y el modelo genera dimensión {vector_size}. Usa --recreate o cambia de colección."
            )
            raise SystemExit(1)

        logger.info(f"La colección {collection_name} ya existe y es compatible.")


# =============================================================================
# EMBEDDINGS E INSERCIÓN
# =============================================================================

def build_payload(doc: dict) -> dict:
    metadata = doc.get("metadata") or {}

    payload = {
        "original_id": doc.get("id"),
        "source_db": doc.get("source_db"),
        "source_file": doc.get("source_file"),
        "annex": doc.get("annex"),
        "record_type": doc.get("record_type"),
        "text": doc.get("text"),
        "metadata": metadata,
    }

    # Campos útiles duplicados de forma intencionada para filtrar cómodamente
    # en Qdrant sin tener que bajar siempre a metadata.*
    useful_metadata_fields = [
        "primary_name",
        "inci_names",
        "cas_numbers",
        "ec_numbers",
        "canonical_key",
        "regulation_class",
        "annex_number",
        "is_colorant",
        "is_preservative",
        "is_uv_filter",
        "status",
        "function_names",
        "classification",
        "cosing_link",
    ]

    for field in useful_metadata_fields:
        if field in metadata:
            payload[field] = metadata[field]

    return payload


def detect_vector_size(model: SentenceTransformer, first_text: str, normalize: bool) -> int:
    vector = model.encode(
        [first_text],
        normalize_embeddings=normalize,
        show_progress_bar=False,
    )[0]

    return len(vector)


def upsert_batch(
    client: QdrantClient,
    collection_name: str,
    model: SentenceTransformer,
    docs: list,
    normalize: bool,
):
    texts = [doc["text"] for doc in docs]

    vectors = model.encode(
        texts,
        batch_size=len(texts),
        normalize_embeddings=normalize,
        show_progress_bar=False,
    )

    points = []

    for doc, vector in zip(docs, vectors):
        original_id = clean_text(doc.get("id"))
        point_id = deterministic_uuid(original_id)

        points.append(
            models.PointStruct(
                id=point_id,
                vector=vector.tolist(),
                payload=build_payload(doc),
            )
        )

    client.upsert(
        collection_name=collection_name,
        points=points,
        wait=True,
    )


# =============================================================================
# CHECKPOINT
# =============================================================================

def make_checkpoint_data(
    input_path: Path,
    input_hash: str,
    collection_name: str,
    model_name: str,
    batch_size: int,
    normalize: bool,
    processed_valid_docs: int,
    inserted_docs: int,
    vector_size: int,
) -> dict:
    return {
        "input_path": str(input_path.resolve()),
        "input_hash_sha256": input_hash,
        "collection_name": collection_name,
        "model_name": model_name,
        "batch_size": batch_size,
        "normalize_embeddings": normalize,
        "processed_valid_docs": processed_valid_docs,
        "inserted_docs": inserted_docs,
        "vector_size": vector_size,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }


def verify_checkpoint_or_ask(
    checkpoint: dict,
    input_path: Path,
    input_hash: str,
    collection_name: str,
    model_name: str,
    normalize: bool,
    yes: bool,
    logger: logging.Logger,
) -> int:
    mismatches = []

    current_input_path = str(input_path.resolve())

    if checkpoint.get("input_path") != current_input_path:
        mismatches.append(("input_path", checkpoint.get("input_path"), current_input_path))

    if checkpoint.get("input_hash_sha256") != input_hash:
        mismatches.append(("input_hash_sha256", checkpoint.get("input_hash_sha256"), input_hash))

    if checkpoint.get("collection_name") != collection_name:
        mismatches.append(("collection_name", checkpoint.get("collection_name"), collection_name))

    if checkpoint.get("model_name") != model_name:
        mismatches.append(("model_name", checkpoint.get("model_name"), model_name))

    if checkpoint.get("normalize_embeddings") != normalize:
        mismatches.append(("normalize_embeddings", checkpoint.get("normalize_embeddings"), normalize))

    if mismatches:
        logger.warning("El checkpoint no coincide exactamente con la ejecución actual:")
        for field, old, new in mismatches:
            logger.warning(f"- {field}: checkpoint={old} | actual={new}")

        if not yes:
            confirmed = ask_confirmation(
                "[AVISO] Estás intentando reanudar con parámetros o archivo distintos."
            )

            if not confirmed:
                logger.error("Reanudación cancelada por el usuario.")
                raise SystemExit(1)
        else:
            logger.warning("Continuando por --yes pese a diferencias en checkpoint.")

    processed = int(checkpoint.get("processed_valid_docs") or 0)
    logger.info(f"Reanudando desde documento válido número: {processed}")
    return processed


# =============================================================================
# PROCESO PRINCIPAL
# =============================================================================

def vectorize_to_qdrant(args, logger: logging.Logger) -> None:
    input_path = Path(args.input)

    if not input_path.exists():
        logger.error(f"No existe el archivo de entrada: {input_path}")
        raise SystemExit(1)

    collection_name = safe_collection_name(args.collection)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else Path(
        f".qdrant_progress_{collection_name}.json"
    )

    logger.info("Inicio de vectorización")
    logger.info(f"Input: {input_path}")
    logger.info(f"Colección: {collection_name}")
    logger.info(f"Modelo: {args.model}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Normalizar embeddings: {not args.no_normalize}")
    logger.info(f"Checkpoint: {checkpoint_path}")

    validation = validate_jsonl(input_path, logger=logger, limit=args.limit)
    abort_if_validation_failed(validation, logger)

    logger.info("Calculando hash SHA256 del archivo de entrada...")
    input_hash = calculate_file_hash(input_path)
    logger.info(f"Hash SHA256: {input_hash}")

    if args.dry_run:
        logger.info("Dry-run completado. No se ha cargado modelo ni se ha escrito en Qdrant.")
        return

    normalize = not args.no_normalize

    resume_from = 0
    checkpoint = None

    if args.resume:
        checkpoint = load_checkpoint(checkpoint_path)

        if checkpoint:
            resume_from = verify_checkpoint_or_ask(
                checkpoint=checkpoint,
                input_path=input_path,
                input_hash=input_hash,
                collection_name=collection_name,
                model_name=args.model,
                normalize=normalize,
                yes=args.yes,
                logger=logger,
            )
        else:
            logger.warning("Se pidió --resume pero no existe checkpoint. Se empezará desde cero.")

    if args.recreate and args.resume and resume_from > 0:
        logger.warning("Has usado --recreate junto con --resume.")
        if not args.yes:
            confirmed = ask_confirmation(
                "[AVISO] --recreate elimina la colección, así que no tiene sentido reanudar."
            )
            if not confirmed:
                logger.error("Ejecución cancelada por el usuario.")
                raise SystemExit(1)
        resume_from = 0

    logger.info("Cargando modelo de embeddings...")
    logger.info("La primera vez puede tardar porque descarga el modelo.")
    embedding_model = SentenceTransformer(args.model)
    logger.info("Modelo cargado correctamente.")

    first_doc = None
    for _, _, doc in iter_jsonl_documents(input_path, start_after_valid_index=0, limit=1):
        first_doc = doc
        break

    if first_doc is None:
        logger.error("No se encontró ningún documento válido para detectar la dimensión.")
        raise SystemExit(1)

    vector_size = detect_vector_size(
        model=embedding_model,
        first_text=first_doc["text"],
        normalize=normalize,
    )
    logger.info(f"Dimensión detectada del vector: {vector_size}")

    client = get_qdrant_client(args.host, args.port, logger)

    prepare_collection(
        client=client,
        collection_name=collection_name,
        vector_size=vector_size,
        recreate=args.recreate,
        logger=logger,
    )

    total_to_process = validation["valid_docs"] - resume_from

    if args.limit is not None:
        total_to_process = min(total_to_process, args.limit)

    logger.info(f"Documentos pendientes de procesar: {total_to_process}")

    start_time = time.time()
    inserted_docs = int(checkpoint.get("inserted_docs") or 0) if checkpoint else 0
    processed_valid_docs = resume_from
    skipped_docs = 0
    failed_batches = 0

    batch = []

    progress = tqdm(total=total_to_process, desc="Vectorizando", unit="docs")

    try:
        for valid_index, line_number, doc in iter_jsonl_documents(
            input_path,
            start_after_valid_index=resume_from,
            limit=args.limit,
        ):
            batch.append(doc)

            if len(batch) < args.batch_size:
                continue

            try:
                upsert_batch(
                    client=client,
                    collection_name=collection_name,
                    model=embedding_model,
                    docs=batch,
                    normalize=normalize,
                )

                processed_valid_docs = valid_index
                inserted_docs += len(batch)
                progress.update(len(batch))

                checkpoint_data = make_checkpoint_data(
                    input_path=input_path,
                    input_hash=input_hash,
                    collection_name=collection_name,
                    model_name=args.model,
                    batch_size=args.batch_size,
                    normalize=normalize,
                    processed_valid_docs=processed_valid_docs,
                    inserted_docs=inserted_docs,
                    vector_size=vector_size,
                )
                save_checkpoint(checkpoint_path, checkpoint_data)

            except Exception as e:
                failed_batches += 1
                skipped_docs += len(batch)
                logger.exception(
                    f"Error insertando lote terminado cerca de línea {line_number}. "
                    f"Se saltan {len(batch)} documentos. Error: {e}"
                )

            finally:
                batch = []

        if batch:
            try:
                upsert_batch(
                    client=client,
                    collection_name=collection_name,
                    model=embedding_model,
                    docs=batch,
                    normalize=normalize,
                )

                processed_valid_docs += len(batch)
                inserted_docs += len(batch)
                progress.update(len(batch))

                checkpoint_data = make_checkpoint_data(
                    input_path=input_path,
                    input_hash=input_hash,
                    collection_name=collection_name,
                    model_name=args.model,
                    batch_size=args.batch_size,
                    normalize=normalize,
                    processed_valid_docs=processed_valid_docs,
                    inserted_docs=inserted_docs,
                    vector_size=vector_size,
                )
                save_checkpoint(checkpoint_path, checkpoint_data)

            except Exception as e:
                failed_batches += 1
                skipped_docs += len(batch)
                logger.exception(
                    f"Error insertando el último lote. Se saltan {len(batch)} documentos. Error: {e}"
                )

    finally:
        progress.close()

    elapsed = time.time() - start_time
    speed = inserted_docs / elapsed if elapsed > 0 else 0

    logger.info("")
    logger.info("Vectorización completada")
    logger.info("------------------------")
    logger.info(f"Colección Qdrant: {collection_name}")
    logger.info(f"Documentos válidos en input: {validation['valid_docs']}")
    logger.info(f"Documentos procesados hasta índice válido: {processed_valid_docs}")
    logger.info(f"Documentos insertados acumulados: {inserted_docs}")
    logger.info(f"Documentos saltados por error de lote: {skipped_docs}")
    logger.info(f"Lotes fallidos: {failed_batches}")
    logger.info(f"Tiempo total de esta ejecución: {elapsed:.2f} segundos")
    logger.info(f"Velocidad media acumulada aprox.: {speed:.2f} documentos/segundo")
    logger.info(f"Checkpoint actualizado en: {checkpoint_path}")


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Vectoriza documentos RAG JSONL y los inserta en Qdrant."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Ruta al JSONL preparado para RAG. Debe contener id, text y metadata.",
    )

    parser.add_argument(
        "--collection",
        required=True,
        help="Nombre de la colección de Qdrant donde insertar los vectores.",
    )

    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="Host de Qdrant. Por defecto: localhost.",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="Puerto de Qdrant. Por defecto: 6333.",
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Modelo SentenceTransformers. Por defecto: {DEFAULT_MODEL}.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Tamaño de lote. Por defecto: {DEFAULT_BATCH_SIZE}.",
    )

    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Elimina y recrea la colección antes de insertar.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Solo valida el JSONL y calcula estadísticas. No vectoriza ni sube a Qdrant.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reanuda desde el checkpoint si existe.",
    )

    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Ruta del checkpoint. Si no se indica, se crea .qdrant_progress_<collection>.json.",
    )

    parser.add_argument(
        "--log-dir",
        default="logs",
        help="Carpeta donde guardar logs. Por defecto: logs.",
    )

    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Desactiva la normalización de embeddings. Por defecto se normalizan.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Procesa solo los primeros N documentos válidos. Útil para pruebas.",
    )

    parser.add_argument(
        "--yes",
        action="store_true",
        help="Acepta automáticamente avisos de checkpoint incompatible o recreate+resume.",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    logger = setup_logger(Path(args.log_dir))

    if args.batch_size <= 0:
        logger.error("--batch-size debe ser mayor que 0.")
        raise SystemExit(1)

    try:
        vectorize_to_qdrant(args, logger)
    except KeyboardInterrupt:
        logger.warning("Ejecución interrumpida por el usuario.")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
