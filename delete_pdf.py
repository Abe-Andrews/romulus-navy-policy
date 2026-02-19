import chromadb
from chromadb.utils import embedding_functions
import os
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURATION ---
DB_PATH = "./chroma_db"
API_KEY = os.getenv("API_KEY")

def delete_pdf(filename):
    print(f"Attempting to delete {filename}...")
    
    # 1. Connect to DB
    chroma_client = chromadb.PersistentClient(path=DB_PATH)
    
    # We need to load the collection. 
    # Even for deletion, it is best practice to load it with the same embedding function
    openai_ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=API_KEY,
        model_name="text-embedding-3-small"
    )

    collection = chroma_client.get_collection(
        name="my_knowledge_base",
        embedding_function=openai_ef
    )

    # 2. Delete by Metadata
    # This looks for all chunks where the "source" metadata matches the filename
    try:
        collection.delete(
            where={"source": filename}
        )
        print(f"Successfully deleted all chunks for: {filename}")
    except Exception as e:
        print(f"Error deleting file: {e}")

if __name__ == "__main__":
    # REPLACE 'your_file.pdf' WITH THE EXACT NAME OF THE FILE YOU WANT TO REMOVE
    file_to_remove = "" 
    delete_pdf(file_to_remove)