import sqlite3
import csv
import os
from datetime import datetime, timedelta

def create_tables(cursor):
    # Create employees table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS employees (
        Employee_ID TEXT PRIMARY KEY,
        First_Name TEXT,
        Last_Name TEXT,
        Phone TEXT,
        Department TEXT
    )
    ''')

    # Create attendance table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS attendance (
        Employee_ID TEXT,
        Date TEXT,
        Check_In TEXT,
        Check_Out TEXT,
        Idle_Time INTEGER,
        FOREIGN KEY (Employee_ID) REFERENCES employees (Employee_ID)
    )
    ''')

    # Create work_activity table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS work_activity (
        Employee_ID TEXT,
        Date TEXT,
        Task_Name TEXT,
        Start_Time TEXT,
        End_Time TEXT,
        Status TEXT,
        Report_Text TEXT,
        Productivity_Score REAL,
        FOREIGN KEY (Employee_ID) REFERENCES employees (Employee_ID)
    )
    ''')

def import_employees(cursor, csv_file):
    try:
        with open(csv_file, 'r') as file:
            csv_reader = csv.DictReader(file)
            for row in csv_reader:
                cursor.execute('''
                INSERT INTO employees (Employee_ID, First_Name, Last_Name, Phone, Department)
                VALUES (?, ?, ?, ?, ?)
                ''', (
                    row['Employee_ID'],
                    row['First_Name'],
                    row['Last_Name'],
                    row['Phone'],
                    row['Department']
                ))
        print(f"Imported employees data from {csv_file}")
    except Exception as e:
        print(f"Error importing employees: {e}")

def import_attendance(cursor, csv_file):
    try:
        with open(csv_file, 'r') as file:
            csv_reader = csv.DictReader(file)
            for row in csv_reader:
                cursor.execute('''
                INSERT INTO attendance (Employee_ID, Date, Check_In, Check_Out, Idle_Time)
                VALUES (?, ?, ?, ?, ?)
                ''', (
                    row['Employee_ID'],
                    row['Date'],
                    row['Check_In'],
                    row['Check_Out'],
                    row['Idle_Time']
                ))
        print(f"Imported attendance data from {csv_file}")
    except Exception as e:
        print(f"Error importing attendance: {e}")

def import_work_activity(cursor, csv_file):
    with open(csv_file, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            cursor.execute('''
            INSERT INTO work_activity (
                Employee_ID, Date, Task_Name, Start_Time, End_Time, 
                Status, Report_Text, Productivity_Score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                row['Employee_ID'],
                row['Date'],
                row['Task_Name'],
                row['Start_Time'],
                row['End_Time'],
                row['Status'],
                row.get('Report_Text', ''),  # Default to empty string if not present
                float(row.get('Productivity_Score', 0.0))  # Default to 0.0 if not present
            ))
    print(f"Imported work activity data from {csv_file}")

def main():
    # Connect to database
    conn = sqlite3.connect('attendance.db')
    cursor = conn.cursor()

    # Create tables
    create_tables(cursor)

    # Import data from CSV files
    if os.path.exists('sample_data/employees.csv'):
        import_employees(cursor, 'sample_data/employees.csv')
    else:
        print("employees.csv not found")

    if os.path.exists('sample_data/attendance.csv'):
        import_attendance(cursor, 'sample_data/attendance.csv')
    else:
        print("attendance.csv not found")

    if os.path.exists('sample_data/work_activity.csv'):
        import_work_activity(cursor, 'sample_data/work_activity.csv')
    else:
        print("work_activity.csv not found")

    # Commit changes and close connection
    conn.commit()
    conn.close()
    print("Import completed")

if __name__ == "__main__":
    main() 