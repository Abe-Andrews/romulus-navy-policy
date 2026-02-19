import psycopg2

# PASTE YOUR *EXTERNAL* RENDER URL HERE
DB_URL = "postgresql://romulus_renchurch_logs_user:pt9esXhu76By1UUmGB8PPLZzugLDh5dS@dpg-d5erfk24d50c73cabau0-a.virginia-postgres.render.com/romulus_renchurch_logs" 

try:
    conn = psycopg2.connect(DB_URL)
    cur = conn.cursor()
    
    cur.execute("""
        SELECT timestamp, user_input, feedback_rating
        FROM chat_logs 
        ORDER BY timestamp DESC 
        LIMIT 10
    """)
    
    rows = cur.fetchall()
    print(f"{'TIME':<25} | {'RATING':<8} | {'MESSAGE'}")
    print("-" * 60)
    
    for row in rows:
        ts = str(row[0])[:19]
        rating = row[2] if row[2] else "-"
        msg = row[1][:50] + "..." if len(row[1]) > 50 else row[1]
        print(f"{ts:<25} | {rating:<8} | {msg}")

    conn.close()

except Exception as e:
    print(f"Error: {e}")