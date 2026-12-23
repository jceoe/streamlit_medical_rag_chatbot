import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chat_history.db"


def init_db():
    """Initialize the SQLite database and create the chat_history table if it doesn't exist."""
    
    conn = sqlite3.connect(DB_PATH)
    
    try:
        # Enable foreign key constraints
        conn.execute("PRAGMA foreign_keys = ON")
        
        # Create database tables
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT 'New chat',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                
                FOREIGN KEY (conversation_id)
                REFERENCES conversations(id)
                ON DELETE CASCADE
            );
            
        """)
        
        conn.commit()
        
    finally:
        conn.close()
        


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at {DB_PATH}")