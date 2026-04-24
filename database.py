import mysql.connector
from datetime import datetime
import os

DB_HOST = "localhost"
DB_USER = "root"
DB_PASSWORD = "root"
DB_NAME = "ai_system"

def get_base_connection():
    return mysql.connector.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASSWORD
    )

def get_connection():
    return mysql.connector.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME
    )

def init_db():
    conn = get_base_connection()
    c = conn.cursor()
    c.execute(f"CREATE DATABASE IF NOT EXISTS {DB_NAME}")
    conn.commit()
    c.close()
    conn.close()

    conn = get_connection()
    c = conn.cursor()
    
    # Emotion users table
    c.execute('''
        CREATE TABLE IF NOT EXISTS emotion_users (
            id INT AUTO_INCREMENT PRIMARY KEY,
            username VARCHAR(255) UNIQUE,
            password VARCHAR(255),
            name VARCHAR(255),
            reg_no VARCHAR(255)
        )
    ''')
    
    # Security users table
    c.execute('''
        CREATE TABLE IF NOT EXISTS security_users (
            id INT AUTO_INCREMENT PRIMARY KEY,
            username VARCHAR(255) UNIQUE,
            password VARCHAR(255),
            name VARCHAR(255),
            reg_no VARCHAR(255)
        )
    ''')

    # Attendance table (Known faces)
    c.execute('''
        CREATE TABLE IF NOT EXISTS attendance (
            id INT AUTO_INCREMENT PRIMARY KEY,
            name VARCHAR(255),
            reg_no VARCHAR(255),
            time DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Unknowns table
    c.execute('''
        CREATE TABLE IF NOT EXISTS unknowns (
            id INT AUTO_INCREMENT PRIMARY KEY,
            image_path VARCHAR(255),
            time DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()

    # Seed an admin user in emotion_users
    c.execute("SELECT * FROM emotion_users WHERE username='admin'")
    if not c.fetchone():
        c.execute('INSERT INTO emotion_users (username, password, name, reg_no) VALUES (%s, %s, %s, %s)',
                  ('admin', 'admin', 'Aasi', '123456'))
        conn.commit()
        
    # Seed an admin user in security_users
    c.execute("SELECT * FROM security_users WHERE username='admin'")
    if not c.fetchone():
        c.execute('INSERT INTO security_users (username, password, name, reg_no) VALUES (%s, %s, %s, %s)',
                  ('admin', 'admin', 'Aasi', '123456'))
        conn.commit()

    c.close()
    conn.close()

def authenticate_user(username, password, user_type):
    conn = get_connection()
    c = conn.cursor(dictionary=True)
    table = "emotion_users" if user_type == "emotion" else "security_users"
    c.execute(f'SELECT * FROM {table} WHERE username=%s AND password=%s', (username, password))
    user = c.fetchone()
    c.close()
    conn.close()
    return user

def get_user_by_username(username, user_type):
    conn = get_connection()
    c = conn.cursor(dictionary=True)
    table = "emotion_users" if user_type == "emotion" else "security_users"
    c.execute(f'SELECT * FROM {table} WHERE username=%s', (username,))
    user = c.fetchone()
    c.close()
    conn.close()
    return user

def log_attendance(name):
    name = name.strip()
    conn = get_connection()
    c = conn.cursor(dictionary=True)
    
    # Try to find user's reg_no from security_users or emotion_users
    c.execute('SELECT reg_no FROM security_users WHERE name=%s UNION SELECT reg_no FROM emotion_users WHERE name=%s', (name, name))
    row = c.fetchone()
    reg_no = row['reg_no'] if row else "Unknown Reg"

    # Check if already logged today or has an entry with no time
    now = datetime.now()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    
    # We look for the most recent record for this person today, OR a record with no time
    c.execute("""
        SELECT id FROM attendance 
        WHERE name=%s AND (time >= %s OR time IS NULL) 
        ORDER BY time DESC LIMIT 1
    """, (name, today_start))
    already_logged = c.fetchone()
    
    if not already_logged:
        c.execute('INSERT INTO attendance (name, reg_no, time) VALUES (%s, %s, %s)', (name, reg_no, now))
        conn.commit()
        print(f"[DATABASE] Logged new attendance for {name} at {now}")
    else:
        # Update existing record with latest time and reg_no if improved
        if reg_no != "Unknown Reg":
             c.execute('UPDATE attendance SET time=%s, reg_no=%s WHERE id=%s', (now, reg_no, already_logged['id']))
        else:
             c.execute('UPDATE attendance SET time=%s WHERE id=%s', (now, already_logged['id']))
        conn.commit()
        print(f"[DATABASE] Updated attendance time for {name} to {now}")

    c.close()
    conn.close()

def log_unknown(image_path):
    conn = get_connection()
    c = conn.cursor()
    c.execute('INSERT INTO unknowns (image_path) VALUES (%s)', (image_path,))
    conn.commit()
    c.close()
    conn.close()

def get_attendance():
    conn = get_connection()
    c = conn.cursor(dictionary=True)
    c.execute('SELECT * FROM attendance ORDER BY time DESC')
    rows = c.fetchall()
    c.close()
    conn.close()
    # Format time for display
    for row in rows:
        if row['time']:
            if isinstance(row['time'], datetime):
                row['time'] = row['time'].strftime('%Y-%m-%d %H:%M:%S')
            else:
                row['time'] = str(row['time'])
        else:
            row['time'] = "N/A"
    return rows

def get_unknowns():
    conn = get_connection()
    c = conn.cursor(dictionary=True)
    c.execute('SELECT * FROM unknowns ORDER BY time DESC')
    rows = c.fetchall()
    c.close()
    conn.close()
    for row in rows:
        if row['time']:
            if isinstance(row['time'], datetime):
                row['time'] = row['time'].strftime('%Y-%m-%d %H:%M:%S')
            else:
                row['time'] = str(row['time'])
        else:
            row['time'] = "N/A"
    return rows

def clear_all_logs():
    conn = get_connection()
    c = conn.cursor()
    c.execute('DELETE FROM attendance')
    c.execute('DELETE FROM unknowns')
    conn.commit()
    c.close()
    conn.close()

def delete_attendance_log(log_id):
    conn = get_connection()
    c = conn.cursor()
    c.execute('DELETE FROM attendance WHERE id=%s', (log_id,))
    conn.commit()
    c.close()
    conn.close()

def delete_unknown_log(log_id):
    conn = get_connection()
    c = conn.cursor()
    c.execute('DELETE FROM unknowns WHERE id=%s', (log_id,))
    conn.commit()
    c.close()
    conn.close()

def register_user(username, password, name, reg_no, user_type):
    conn = get_connection()
    c = conn.cursor(dictionary=True)
    table = "emotion_users" if user_type == "emotion" else "security_users"
    
    # Check if username already exists
    c.execute(f'SELECT id FROM {table} WHERE username=%s', (username,))
    if c.fetchone():
        c.close()
        conn.close()
        return False, "Username already exists"
    
    try:
        c.execute(f'INSERT INTO {table} (username, password, name, reg_no) VALUES (%s, %s, %s, %s)',
                  (username, password, name, reg_no))
        conn.commit()
        c.close()
        conn.close()
        return True, "Registration successful"
    except Exception as e:
        c.close()
        conn.close()
        return False, str(e)
