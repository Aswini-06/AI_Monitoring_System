import database

def show_tables():
    print("\n" + "="*50)
    print("--- ATTENDANCE LOGS ---")
    print("="*50)
    attendance = database.get_attendance()
    if attendance:
        for r in attendance:
            print(f"ID: {r.get('id')} | Name: {r.get('name'):<15} | Reg: {r.get('reg_no'):<15} | Time: {r.get('time')}")
    else:
        print("No attendance records found.")

    print("\n" + "="*50)
    print("--- UNKNOWN PERSON ALERTS ---")
    print("="*50)
    unknowns = database.get_unknowns()
    if unknowns:
        for r in unknowns:
            print(f"ID: {r.get('id')} | Path: {r.get('image_path'):<30} | Time: {r.get('time')}")
    else:
        print("No unknown person alerts found.")
    print("="*50 + "\n")

if __name__ == "__main__":
    try:
        show_tables()
    except Exception as e:
        print(f"Error viewing database: {e}")
