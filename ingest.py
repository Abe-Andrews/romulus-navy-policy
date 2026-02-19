import os
import time
import concurrent.futures
from pypdf import PdfReader
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = "romulus-renchurch-employee"

# --- CONFIGURATION ---
PDF_FOLDER = 'pdfs'
INTERNAL_FOLDER = 'internal_docs' # <--- NEW CONFIG
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MAX_WORKERS = 2  # Number of parallel threads for OpenAI calls

# Initialize Client
client = OpenAI(api_key=OPENAI_API_KEY)

def call_openai_with_backoff(func, *args, **kwargs):
    """
    Wrapper to handle OpenAI 429 Rate Limit errors with exponential backoff.
    """
    max_retries = 6
    base_delay = 2  # Start with 2 seconds
    
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            error_msg = str(e)
            # Check for Rate Limit (429)
            if "429" in error_msg:
                sleep_time = base_delay * (2 ** attempt) # 2s, 4s, 8s, 16s...
                print(f"  [429 Rate Limit] Retrying in {sleep_time}s...")
                time.sleep(sleep_time)
            else:
                # If it's not a rate limit (e.g., auth error), raise it immediately
                raise e
    
    print("  Error: Max retries exceeded for OpenAI API.")
    return None

def generate_document_summary(document_text):
    """
    Generates a high-level summary of the document with Retry Logic.
    """
    # Truncate to avoid token limits just for the summary generation
    truncated_text = document_text[:50000] 
    
    prompt = f"""
    <document>
    {truncated_text}
    </document>
    Please provide a concise summary (3-5 sentences) of this document. 
    Focus on the main topics, entities, and purpose of the document. 
    This summary will be used to provide context for individual chunks of text from this file.
    """
    
    try:
        response = call_openai_with_backoff(
            client.chat.completions.create,
            model="gpt-4o-mini", 
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=200
        )
        
        if response:
            return response.choices[0].message.content.strip()
        else:
            return "General document context."
            
    except Exception as e:
        print(f"  Error generating document summary: {e}")
        return "General document context."

def generate_chunk_context(document_summary, chunk_content):
    prompt = f"""
    <document_summary>
    {document_summary}
    </document_summary>
    Here is a chunk of text from that document:
    <chunk>
    {chunk_content}
    </chunk>
    Based on the document summary above, provide a short, succinct context to situate this chunk. 
    Answer only with the succinct context and nothing else.
    """
    
    try:
        response = call_openai_with_backoff(
            client.chat.completions.create,
            model="gpt-4o-mini", 
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=100
        )
        
        if response:
            return response.choices[0].message.content.strip()
        
    except Exception as e:
        print(f"  Failed to generate context for chunk: {e}")
        
    return ""

def get_embedding(text):
    text = text.replace("\n", " ")
    try:
        response = call_openai_with_backoff(
            client.embeddings.create,
            input=[text], 
            model="text-embedding-3-small"
        )
        if response:
            return response.data[0].embedding
    except Exception as e:
        print(f"  Embedding failed: {e}")
    return []

def find_nearest_whitespace(text, index, direction="forward"):
    """
    Searches for the nearest whitespace to avoid cutting words in half.
    direction: "forward" to extend chunk, "backward" to shrink chunk.
    """
    if index < 0: return 0
    if index >= len(text): return len(text)

    # If we are already on a space, great.
    if text[index].isspace():
        return index

    offset = 0
    while True:
        offset += 1
        
        # Check bounds
        if direction == "forward":
            curr = index + offset
            if curr >= len(text): return len(text)
        else: # backward
            curr = index - offset
            if curr < 0: return 0

        if text[curr].isspace():
            return curr
        
        # Safety break to prevent infinite loops on massive words/garbage
        if offset > 50: 
            return index # Give up and slice blindly


def process_single_chunk(chunk_data, doc_summary):
    """
    Worker function to process a single chunk in parallel.
    Generates context -> Creates Enriched Text -> Gets Embedding
    """
    try:
        # 1. Generate Context
        context = generate_chunk_context(doc_summary, chunk_data['text'])
        
        # 2. Enrich Text (This is what actually gets embedded)
        enriched_text = (
            f"{context}\n\n"
            f"Source: {chunk_data['filename']} | Page: {chunk_data['page']}\n" 
            f"{chunk_data['text']}"
        )
        
        # 3. Get Embedding
        embedding = get_embedding(enriched_text)
        
        if not embedding:
            return None

        # 4. Return Vector Object
        return {
            "id": chunk_data['id'],
            "values": embedding,
            "metadata": {
                "source": chunk_data['filename'],
                "page": chunk_data['page'],
                "text": chunk_data['text'],
                "context": context,
                "category": chunk_data['category']
            }
        }
    except Exception as e:
        print(f"Error processing chunk {chunk_data['id']}: {e}")
        return None

def ingest_pdfs():
    print("Connecting to Pinecone...")
    pc = Pinecone(api_key=PINECONE_API_KEY)

    # Check if index exists, if not try to create it
    if PINECONE_INDEX_NAME not in pc.list_indexes().names():
        try:
            pc.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=1536,
                metric='cosine',
                spec=ServerlessSpec(cloud='aws', region='us-east-1')
            )
            print(f"Created new index: {PINECONE_INDEX_NAME}")
        except Exception as e:
            print(f"Could not create index (might already exist or plan limit reached): {e}")
    
    index = pc.Index(PINECONE_INDEX_NAME)

    # Define folders to scan
    folders_to_scan = [PDF_FOLDER, INTERNAL_FOLDER] # <--- LIST BOTH FOLDERS

    for current_folder in folders_to_scan:
        if not os.path.exists(current_folder):
            print(f"Skipping {current_folder} (not found)...")
            continue

        print(f"Scanning {current_folder} for PDFs...")

        for root, dirs, files in os.walk(current_folder):
            for filename in files:
                if not filename.endswith('.pdf'):
                    continue

                relative_path = os.path.relpath(root, current_folder)
                category = "General" if relative_path == "." else relative_path
                filepath = os.path.join(root, filename)
                
                print(f"Processing {filename} (Category: {category})...")
            
                try:
                    reader = PdfReader(filepath)
                except Exception as e:
                    print(f"Skipping {filename} due to read error: {e}")
                    continue
            
                # --- 1. BUILD CONTINUOUS TEXT STREAM & PAGE MAP ---
                full_doc_text = ""
                page_map = [] # List of tuples: (start_index, end_index, page_number)
                current_char_index = 0

                for page_index, page in enumerate(reader.pages):
                    page_text = page.extract_text() or ""
                    
                    # Normalize spacing slightly to avoid glueing words together across pages
                    if page_text and page_text[-1] not in [" ", "\n"]:
                        page_text += " "

                    start_index = current_char_index
                    end_index = current_char_index + len(page_text)
                    
                    # Store mapping
                    page_map.append((start_index, end_index, page_index + 1))
                    
                    # Append to full text
                    full_doc_text += page_text
                    current_char_index = end_index

                print(f"  Generating summary for {filename}...")
                doc_summary = generate_document_summary(full_doc_text)
                print(f"  Summary generated. Slicing raw chunks...")

                # --- 2. CREATE RAW CHUNKS (CPU WORK) ---
                # We iterate over full_doc_text first to define the chunks boundaries
                raw_chunks = []
            
                i = 0
                while i < len(full_doc_text):
                    # 1. Determine the rough end index
                    end_target = i + CHUNK_SIZE
                    
                    # 2. Snap to nearest whitespace (backward) to avoid cutting words
                    end_index = find_nearest_whitespace(full_doc_text, end_target, direction="backward")
                    
                    # Safety: If snapping pushed us back behind start, force a cut
                    if end_index <= i:
                        end_index = min(i + CHUNK_SIZE, len(full_doc_text))

                    chunk_text = full_doc_text[i : end_index].strip()
                    
                    # 3. Calculate next start (Overlap logic)
                    next_start_target = end_index - CHUNK_OVERLAP
                    next_start = find_nearest_whitespace(full_doc_text, next_start_target, direction="backward")
                    
                    # Safety: Prevent infinite loops
                    if next_start <= i:
                        next_start = i + CHUNK_SIZE 

                    if len(chunk_text) >= 50:
                        # Find Page Number (using midpoint of chunk)
                        chunk_page_num = 1
                        midpoint = i + (len(chunk_text) // 2)
                        
                        for start, end, p_num in page_map:
                            if start <= midpoint < end:
                                chunk_page_num = p_num
                                break
                        
                        chunk_id = f"{filename}_idx{i}"

                        # Store raw data for parallel processing
                        raw_chunks.append({
                            "id": chunk_id,
                            "text": chunk_text,
                            "page": chunk_page_num,
                            "filename": filename,
                            "category": category
                        })
                    
                    # Advance the loop
                    i = next_start

                print(f"  Prepared {len(raw_chunks)} raw chunks. Processing with AI in parallel...")

                # --- 3. PARALLEL PROCESSING (IO WORK) ---
                vectors_to_upsert = []
                
                # Using ThreadPoolExecutor to run API calls in parallel
                with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                    # We map the process_single_chunk function to each raw_chunk
                    future_to_chunk = {
                        executor.submit(process_single_chunk, chunk, doc_summary): chunk 
                        for chunk in raw_chunks
                    }
                    
                    for future in concurrent.futures.as_completed(future_to_chunk):
                        result = future.result()
                        if result:
                            vectors_to_upsert.append(result)

                print(f"--- {filename}: Generated {len(vectors_to_upsert)} vectors. Upserting... ---")

                # --- 4. BATCH UPSERT ---
                BATCH_SIZE = 100 
                for i in range(0, len(vectors_to_upsert), BATCH_SIZE):
                    batch = vectors_to_upsert[i : i + BATCH_SIZE]
                    try:
                        index.upsert(vectors=batch)
                    except Exception as e:
                        print(f"  Error on upsert batch: {e}")
                        time.sleep(2) # Backoff slightly

    print("--- INGESTION COMPLETE ---")

if __name__ == "__main__":
    if not OPENAI_API_KEY or not PINECONE_API_KEY:
        print("Error: Keys not found. Check .env file.")
    else:
        ingest_pdfs()