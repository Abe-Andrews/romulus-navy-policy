import os
import json 
import datetime
import csv
import io
import uuid
from functools import wraps
from zoneinfo import ZoneInfo # <--- ADD THIS
import psycopg2 
from psycopg2.extras import RealDictCursor
from flask import Flask, render_template, request, jsonify, send_from_directory, session, redirect, url_for, Response
from openai import OpenAI
from pinecone import Pinecone
from dotenv import load_dotenv
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import cohere #

# --- IMPORT CONFIG ---
from config import ClientConfig

# Load environment variables
load_dotenv()

app = Flask(__name__)

# --- CONFIGURATION ---
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev_key_fallback")
SITE_PASSWORD = os.getenv("SITE_PASSWORD")
DATABASE_URL = os.getenv("DATABASE_URL") # This comes from Render

co = cohere.Client(api_key=os.getenv("COHERE_API_KEY"))
API_KEY = os.getenv("API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = "romulus-navy" 

client = OpenAI(api_key=API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)

PDF_FOLDER = 'pdfs'
INTERNAL_FOLDER = 'internal_docs' # <--- ADD THIS

# INITIALIZE LIMITER
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["200 per day", "50 per hour"],
    storage_uri="memory://"
)

# --- DATABASE FUNCTIONS (NEW) ---
def get_db_connection():
    """Establishes a connection to the PostgreSQL database."""
    if not DATABASE_URL:
        return None
    try:
        conn = psycopg2.connect(DATABASE_URL)
        return conn
    except Exception as e:
        print(f"DB Connection Error: {e}")
        return None

def init_db():
    """Creates the logging table if it doesn't exist."""
    conn = get_db_connection()
    if not conn:
        print("Warning: No database connection. Logging will be disabled.")
        return

    create_table_query = """
    CREATE TABLE IF NOT EXISTS chat_logs (
        id SERIAL PRIMARY KEY,
        interaction_id VARCHAR(50) UNIQUE NOT NULL,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        ip_address VARCHAR(50),
        user_identity VARCHAR(100),
        source_selected VARCHAR(255),
        page_selected INT,
        user_input TEXT,
        bot_response TEXT,
        feedback_rating VARCHAR(10) -- 'up' or 'down'
    );
    """
    try:
        cur = conn.cursor()
        cur.execute(create_table_query)
        conn.commit()
        cur.close()
        conn.close()
        print("Database initialized successfully.")
    except Exception as e:
        print(f"Error initializing database: {e}")

# Run DB init on startup
with app.app_context():
    init_db()

# --- AUTHENTICATION DECORATOR ---
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        # Check if user is authenticated in session
        if not session.get('authenticated'):
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# --- LOGIN ROUTE ---
@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        # Check password against .env
        if request.form.get('password') == SITE_PASSWORD:
            session['authenticated'] = True
            return redirect(url_for('home'))
        else:
            error = 'Invalid Password'
    return render_template('login.html', error=error)

# --- PROTECTED ROUTES ---
@app.route('/pdfs/<path:filename>')
@login_required  # Protect PDFs
def serve_pdf(filename):
    try:
        # 1. Search in visible PDF_FOLDER (Root & Subfolders)
        if os.path.exists(os.path.join(PDF_FOLDER, filename)):
            return send_from_directory(PDF_FOLDER, filename)
            
        for root, dirs, files in os.walk(PDF_FOLDER):
            if filename in files:
                return send_from_directory(root, filename)

        # 2. Search in hidden INTERNAL_FOLDER (NEW)
        # This ensures links work if the AI cites a hidden doc, 
        # but the doc won't appear in the sidebar list.
        if os.path.exists(os.path.join(INTERNAL_FOLDER, filename)):
             return send_from_directory(INTERNAL_FOLDER, filename)

        for root, dirs, files in os.walk(INTERNAL_FOLDER):
            if filename in files:
                return send_from_directory(root, filename)

        return "File not found", 404
    except Exception as e:
        return f"Error serving file: {e}", 404
    
@app.route('/')
@limiter.exempt
@login_required  # Protect Home
def home():
    return render_template('index.html', config=ClientConfig)

@app.route('/sources', methods=['GET'])
@login_required
def get_sources():
    try:
        if not os.path.exists(PDF_FOLDER):
            return jsonify({})
            
        sources = {}
        # Walk through all folders to find PDFs
        for root, dirs, files in os.walk(PDF_FOLDER):
            for file in files:
                if file.endswith('.pdf'):
                    # Get folder name relative to 'pdfs'
                    rel_path = os.path.relpath(root, PDF_FOLDER)
                    # If in root, call it 'General', else use folder name
                    category = "General" if rel_path == "." else rel_path
                    
                    if category not in sources:
                        sources[category] = []
                    sources[category].append(file)
                    
        return jsonify(sources)
    except Exception as e:
        print(f"Error fetching sources: {e}")
        return jsonify({})

# --- HELPER FUNCTIONS ---

def get_embedding(text):
    text = text.replace("\n", " ")
    return client.embeddings.create(input=[text], model="text-embedding-3-small").data[0].embedding

# (RESTORED)
def validate_request(data, valid_sources):
    history = data.get('history')
    if not isinstance(history, list):
        return False, "Invalid history format. Must be a list."
    if len(history) > 50: 
        return False, "Conversation too long. Please start a new chat."
    for msg in history:
        if not isinstance(msg, dict) or 'role' not in msg or 'content' not in msg:
            return False, "Invalid message structure."
        if msg['role'] not in ['user', 'assistant', 'system']:
            return False, f"Invalid role: {msg.get('role')}"
        if not isinstance(msg['content'], str):
            return False, "Message content must be text."
        if len(msg['content']) > 200000:
            return False, "Message is too long. Max 2000 characters."
            
    source = data.get('source')
    if source and source != "All":
        if source.startswith("category:"):
            return True, ""
        
        if source not in valid_sources:
            return False, f"Invalid source selected: {source}"
            
    return True, ""
# (UPDATED)
def log_interaction_to_db(interaction_id, ip_address, source, page, user_input, bot_response):
    conn = get_db_connection()
    if not conn:
        return # Skip if no DB configured

    try:
        cur = conn.cursor()
        query = """
            INSERT INTO chat_logs 
            (interaction_id, ip_address, user_identity, source_selected, page_selected, user_input, bot_response, timestamp)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """
        user_identity = f"Session_{ip_address}" 
        
        cur.execute(query, (
            interaction_id,
            ip_address,
            user_identity,
            source,
            page,
            user_input,
            bot_response,
            # CHANGE THIS LINE BELOW:
            datetime.datetime.now(ZoneInfo("America/New_York")) 
        ))
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        print(f"Error logging to DB: {e}")

def rewrite_query(history):
    # Safety check
    if not history: return ""

    last_user_input = history[-1]['content']
    
    # Prepare history string
    if len(history) > 1:
        recent_history = history[-5:-1]
        history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in recent_history])
    else:
        history_str = "No prior conversation."

    # NEW PROMPT: Handles both Context Resolution AND Query Expansion
    # We explicitly tell it: If it's already a good question, leave it alone.
    rewrite_prompt = f"""
    You are a Search Query Optimizer. Your goal is to generate the best possible search query for a vector database.

    1. **Contextual Dependency:** If the "User Input" refers to previous context (e.g., "how much is it?", "where is that?"), rewrite it into a full standalone question using the "Chat History".
    2. **Vague/Imperative Inputs:** If the "User Input" is short, vague, or imperative (e.g., "benefits", "PTO", "tell me about health"), expand it into a specific, natural language question (e.g., "What are the details regarding PTO?", "What are the health benefits?").
    3. **Already Good:** If the "User Input" is already a clear, specific, standalone question, return it EXACTLY as is.

    Chat History:
    {history_str}
    
    User Input: {last_user_input}
    
    Output ONLY the optimized query. Do not wrap it in quotes.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": rewrite_prompt}],
            temperature=0.0,
            max_tokens=200
        )
        rewritten = response.choices[0].message.content.strip()
        
        # Log strictly for debugging
        if rewritten != last_user_input:
            print(f"Original: '{last_user_input}' -> Optimized: '{rewritten}'")
            
        return rewritten
    except Exception as e:
        print(f"Rewrite Error: {e}")
        return last_user_input

# --- API ENDPOINTS ---

@app.route('/feedback', methods=['POST'])
@login_required
def feedback():
    data = request.json
    interaction_id = data.get('interaction_id')
    rating = data.get('rating') # 'up' or 'down'
    
    conn = get_db_connection()
    if conn:
        try:
            cur = conn.cursor()
            # We UPDATE the existing row that matches the interaction_id
            query = "UPDATE chat_logs SET feedback_rating = %s WHERE interaction_id = %s"
            cur.execute(query, (rating, interaction_id))
            conn.commit()
            cur.close()
            conn.close()
            return jsonify({"status": "success"})
        except Exception as e:
            print(f"Feedback DB Error: {e}")
            return jsonify({"status": "error", "message": str(e)}), 500
            
    return jsonify({"status": "skipped", "message": "No DB connection"})

@app.route('/chat', methods=['POST'])
@limiter.limit("10 per minute")
@login_required 
def chat():
    if not request.is_json:
        return jsonify({'response': "Error: Content-Type must be application/json"}), 400
        
    data = request.json
    history = data.get('history', [])
    selected_source = data.get('source')

    if not history:
        return jsonify({'response': "No input received."})
    
    # --- INPUT VALIDATION ---
    valid_sources = []
    try:
        if os.path.exists(PDF_FOLDER):
            for root, dirs, files in os.walk(PDF_FOLDER):
                for f in files:
                    if f.endswith('.pdf'):
                        valid_sources.append(f)
        
        is_valid, error_msg = validate_request(data, valid_sources)
        if not is_valid:
            return jsonify({'response': f"Security Warning: {error_msg}"})
        
    except Exception as e:
        print(f"Validation Error: {e}")
        return jsonify({'response': "Error validating request."})

    interaction_id = str(uuid.uuid4())
    primary_source = None 
    primary_page = None 
    bot_response = "Sorry, I encountered an error."

    try:
        # 1. REWRITE QUERY
        search_query = rewrite_query(history)

        # 2. EMBED
        query_embedding = get_embedding(search_query)

        # 3. QUERY PINECONE (Broad Retrieval)
    # Fetch 50 candidates to cast a wide net
    # Capture the new 'sources' list from frontend
        selected_sources = data.get('sources', []) 
        
        filter_dict = {}

        # Logic: If specific sources are selected (and it's not "All"), filter by them.
        if selected_sources and "All" not in selected_sources:
            # Pinecone uses the "$in" operator to match ANY item in the list
            filter_dict = {
                "source": {"$in": selected_sources}
            }

        initial_results = index.query(
            vector=query_embedding,
            top_k=50, 
            include_metadata=True,
            filter=filter_dict if filter_dict else None
        )

        valid_chunks = []
        collected_sources = [] # New list to hold multiple sources
        seen_filenames = set() # Helper to avoid duplicate sources (e.g. same file, different page)

        # --- RERANKING IMPLEMENTATION ---
        if initial_results['matches']:
            docs_to_rerank = [match['metadata']['text'] for match in initial_results['matches']]
            
            try:
                rerank_response = co.rerank(
                    model="rerank-english-v3.0",
                    query=search_query,
                    documents=docs_to_rerank,
                    top_n=10, 
                )

                for i, hit in enumerate(rerank_response.results):
                    # 1. Threshold Check: Allow context if score > 0.15
                    if hit.relevance_score > 0.15:
                        original_match = initial_results['matches'][hit.index]
                        chunk_text = original_match['metadata'].get('text', '')
                        source_name = original_match['metadata'].get('source', 'Unknown')
                        page_num = original_match['metadata'].get('page', '?')

                        # Stamp the source onto the text
                        formatted_chunk = f"Source: {source_name} | Page: {page_num}\n{chunk_text}"
                        valid_chunks.append(formatted_chunk)
                        
                        # 2. Source Collection Logic
                        # FIX: Align this with the context threshold (> 0.15)
                        # We don't need a separate threshold of 0.40 anymore.
                        src_file = original_match['metadata'].get('source')
                        src_page = original_match['metadata'].get('page', 1)
                        
                        if src_file not in seen_filenames:
                            collected_sources.append({
                                "source": src_file,
                                "page": int(src_page)
                            })
                            seen_filenames.add(src_file)

            except Exception as e:
                print(f"Reranking Error: {e}")
                # If reranker crashes, valid_chunks stays empty, triggering the fallback below.

        # --- FALLBACK LOGIC (CRITICAL FIX) ---
        # If Reranker was too strict (valid_chunks is empty), fallback to raw Pinecone results
        if not valid_chunks and initial_results['matches']:
            print("Reranking yielded no results. Falling back to top vector matches.")
            
            # Grab top 3 raw matches regardless of score
            for m in initial_results['matches'][:3]:
                source_name = m['metadata'].get('source', 'Unknown')
                page_num = m['metadata'].get('page', '?')
                chunk_text = m['metadata'].get('text', '')
                
                formatted_chunk = f"Source: {source_name} | Page: {page_num}\n{chunk_text}"
                valid_chunks.append(formatted_chunk)
                
                src_file = m['metadata']['source']
                src_page = m['metadata'].get('page', 1)
                
                if src_file not in seen_filenames:
                    collected_sources.append({
                        "source": src_file,
                        "page": int(src_page)
                    })
                    seen_filenames.add(src_file)
            
        # Set primary source for backward compatibility (The #1 winner)
        primary_source = collected_sources[0]['source'] if collected_sources else None
        primary_page = collected_sources[0]['page'] if collected_sources else None
                
        # 4. GENERATE RESPONSE (Existing logic...)
        # ...

        if not valid_chunks:
            context_text = "System Note: No relevant documents were found for this query. You may answer using your general knowledge, but please mention that you are doing so."
        else:
            context_text = "\n\n---\n\n".join(valid_chunks)
            
        #4. GENERATE REPOSONSE
        current_date_str = datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%A, %B %d, %Y")

        system_prompt = ClientConfig.SYSTEM_PROMPT_TEMPLATE.format(
            company_name=ClientConfig.COMPANY_NAME_TEXT,
            context_text=context_text,
            current_date=current_date_str # <--- ADD THIS
        )

        messages_payload = [{"role": "system", "content": system_prompt}] + history

        chat_completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages_payload
        )
        bot_response = chat_completion.choices[0].message.content

        # 5. LOG TO DB
        log_interaction_to_db(
            interaction_id=interaction_id,
            ip_address=get_remote_address(),
            source=primary_source,
            page=primary_page,
            user_input=history[-1]['content'],
            bot_response=bot_response
        )

    except Exception as e:
        print(f"Error: {e}")
        bot_response = "Sorry, I encountered an error processing your request."

    return jsonify({
        'response': bot_response, 
        'id': interaction_id, 
        'source': primary_source, # Keeps the "View PDF" button working for the best match
        'page': primary_page,
        'sources': collected_sources # New field: Frontend can loop through this to show multiple citations
    })

@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    error = None
    if request.method == 'POST':
        if request.form.get('password') == os.getenv("ADMIN_PASSWORD", "admin"):
            session['admin_authenticated'] = True
            return redirect(url_for('admin_dashboard'))
        else:
            error = 'Invalid Admin Password'
    return render_template('admin_login.html', error=error)

@app.route('/admin/dashboard')
def admin_dashboard():
    # 1. Protect the route
    if not session.get('admin_authenticated'):
        return redirect(url_for('admin_login'))

    conn = get_db_connection()
    logs = []
    stats = {
        "total": 0,
        "thumbs_up": 0,
        "thumbs_down": 0,
        "recent_24h": 0
    }

    if conn:
        try:
            # Use RealDictCursor to access columns by name in the template
            cur = conn.cursor(cursor_factory=RealDictCursor)
            
            # Fetch Logs (Newest First)
            cur.execute("""
                SELECT * FROM chat_logs 
                ORDER BY timestamp DESC 
                LIMIT 200
            """)
            logs = cur.fetchall()

            # Calculate Stats
            cur.execute("SELECT COUNT(*) as c FROM chat_logs")
            stats["total"] = cur.fetchone()['c']

            cur.execute("SELECT COUNT(*) as c FROM chat_logs WHERE feedback_rating = 'up'")
            stats["thumbs_up"] = cur.fetchone()['c']

            cur.execute("SELECT COUNT(*) as c FROM chat_logs WHERE feedback_rating = 'down'")
            stats["thumbs_down"] = cur.fetchone()['c']
            
            # Count chats in last 24 hours
            cur.execute("SELECT COUNT(*) as c FROM chat_logs WHERE timestamp > NOW() - INTERVAL '24 hours'")
            stats["recent_24h"] = cur.fetchone()['c']

            cur.close()
            conn.close()
        except Exception as e:
            print(f"Admin DB Error: {e}")
            return f"Database Error: {e}"

    return render_template('admin_dashboard.html', logs=logs, stats=stats)

@app.route('/admin/logout')
def admin_logout():
    session.pop('admin_authenticated', None)
    return redirect(url_for('admin_login'))

@app.route('/admin/export')
def export_logs():
    # 1. Protect the route
    if not session.get('admin_authenticated'):
        return redirect(url_for('admin_login'))
    
    conn = get_db_connection()
    if not conn:
        return "Database Connection Error", 500

    try:
        cur = conn.cursor()
        
        # 2. SELECT only human-readable columns
        # We exclude: id, interaction_id, ip_address, and user_identity (since it contains IP)
        query = """
            SELECT 
                timestamp, 
                user_input, 
                bot_response, 
                source_selected, 
                page_selected, 
                feedback_rating 
            FROM chat_logs 
            ORDER BY timestamp DESC
        """
        
        cur.execute(query)
        rows = cur.fetchall()
        
        # 3. Define Friendly Headers (Must match the order of the SELECT statement above)
        friendly_headers = [
            "Date & Time", 
            "User Question", 
            "AI Response", 
            "Source Document", 
            "Page Number", 
            "Feedback"
        ]
        
        # 4. Generate CSV in memory
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Write the friendly header row
        writer.writerow(friendly_headers)
        
        # Write the data rows
        writer.writerows(rows)
        
        # Reset buffer position to the beginning
        output.seek(0)
        
        # 5. Return as a downloadable file
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment;filename=romulus_chat_logs.csv"}
        )

    except Exception as e:
        print(f"Export Error: {e}")
        return f"Export failed: {e}", 500
    finally:
        if conn:
            cur.close()
            conn.close()

if __name__ == '__main__':
    app.run(debug=True)