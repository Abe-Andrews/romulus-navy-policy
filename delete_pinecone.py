import os
from pinecone import Pinecone

# Initialize the client
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))

# Connect to your specific index
index = pc.Index("romulus-index")

# Wipe a specific namespace clean
index.delete(
    delete_all=True, 
    namespace="your-namespace" 
)