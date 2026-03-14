import sqlite3
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

class Database:
    def __init__(self, db_file='attendance.db'):
        self.db_file = db_file
        self.create_tables()
        self.update_work_activity_table()  # Update the table structure

    def create_tables(self):
        conn = sqlite3.connect(self.db_file)
        cursor = conn.cursor()

        # Create employees table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS employees (
            Employee_ID INTEGER PRIMARY KEY,
            First_Name TEXT NOT NULL,
            Last_Name TEXT NOT NULL,
            Phone TEXT,
            Department TEXT
        )
        ''')

        # Create attendance table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS attendance (
            Employee_ID INTEGER,
            Date DATE,
            Check_In TIME,
            Check_Out TIME,
            Idle_Time_Minutes INTEGER,
            FOREIGN KEY (Employee_ID) REFERENCES employees (Employee_ID)
        )
        ''')

        # Create work activity table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS work_activity (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            Employee_ID INTEGER,
            Date TEXT,
            Task_Name TEXT,
            Start_Time TEXT,
            End_Time TEXT,
            Status TEXT,
            Report_Text TEXT,
            Productivity_Score REAL,
            FOREIGN KEY (Employee_ID) REFERENCES employees(Employee_ID)
        )
        ''')

        # Create datasets table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS datasets (
            Employee_ID INTEGER PRIMARY KEY,
            full_name TEXT,
            number_of_images INTEGER,
            created_date DATE,
            FOREIGN KEY (Employee_ID) REFERENCES employees (Employee_ID)
        )
        ''')

        conn.commit()
        conn.close()

    def get_employee_list(self):
        conn = sqlite3.connect(self.db_file)
        cursor = conn.cursor()
        cursor.execute("SELECT Employee_ID, First_Name, Last_Name, Department FROM employees")
        employees = cursor.fetchall()
        conn.close()
        return employees

    def get_attendance_records(self, employee_id=None):
        conn = sqlite3.connect(self.db_file)
        cursor = conn.cursor()
        
        if employee_id:
            query = """
                SELECT a.*, e.First_Name, e.Last_Name 
                FROM attendance a 
                JOIN employees e ON a.Employee_ID = e.Employee_ID 
                WHERE a.Employee_ID = ?
                ORDER BY a.Date DESC, a.Check_In DESC
            """
            cursor.execute(query, (employee_id,))
        else:
            query = """
                SELECT a.*, e.First_Name, e.Last_Name 
                FROM attendance a 
                JOIN employees e ON a.Employee_ID = e.Employee_ID 
                ORDER BY a.Date DESC, a.Check_In DESC
            """
            cursor.execute(query)
            
        records = cursor.fetchall()
        conn.close()
        return records

    def get_work_activities(self, employee_id, date):
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            cursor.execute('''
            SELECT Task_Name, Start_Time, End_Time, Status, Report_Text, Productivity_Score
            FROM work_activity
            WHERE Employee_ID = ? AND Date = ?
            ''', (employee_id, date))
            return cursor.fetchall()
        except Exception as e:
            print(f"Error getting work activities: {e}")
            return []

    def get_employee_details(self, employee_id):
        conn = sqlite3.connect(self.db_file)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT * FROM employees 
            WHERE Employee_ID = ?
        """, (employee_id,))
        
        employee = cursor.fetchone()
        conn.close()
        return employee

    def add_employee(self, employee_data):
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            # Check if employee_id already exists
            cursor.execute("SELECT Employee_ID FROM employees WHERE Employee_ID = ?", (employee_data[0],))
            if cursor.fetchone():
                raise Exception("Employee ID already exists")
                
            cursor.execute('''
            INSERT INTO employees (Employee_ID, First_Name, Last_Name, Phone, Department)
            VALUES (?, ?, ?, ?, ?)
            ''', employee_data)
            conn.commit()
            conn.close()
            print(f"Employee added successfully with ID: {employee_data[0]}")
        except Exception as e:
            print(f"Error adding employee: {str(e)}")
            raise

    def mark_attendance(self, employee_id, attendance_type):
        conn = sqlite3.connect(self.db_file)
        cursor = conn.cursor()
        current_time = datetime.now().strftime("%I:%M:%S %p")
        current_date = datetime.now().strftime("%d-%m-%Y")

        if attendance_type == "in":
            cursor.execute('''
            INSERT INTO attendance (Employee_ID, Date, Check_In, Check_Out, Idle_Time_Minutes)
            VALUES (?, ?, ?, ?, ?)
            ''', (employee_id, current_date, current_time, "", 0))
        else:
            cursor.execute('''
            UPDATE attendance SET 
                Check_Out = ?, 
                Idle_Time_Minutes = ?
            WHERE Employee_ID = ? AND Date = ? AND Check_Out = ""
            ''', (current_time, 0, employee_id, current_date))

        conn.commit()
        conn.close()

    def get_attendance_status(self, employee_id):
        conn = sqlite3.connect(self.db_file)
        cursor = conn.cursor()
        current_date = datetime.now().strftime("%d-%m-%Y")
        
        cursor.execute("""
        SELECT Check_In, Check_Out FROM attendance 
        WHERE Employee_ID = ? AND Date = ?
        """, (employee_id, current_date))
        
        status = cursor.fetchone()
        conn.close()
        
        if not status:
            return "in"  # Need to mark entry
        elif status[1] == "":
            return "out"  # Need to mark exit
        else:
            return "completed"  # Already marked both in and out

    def update_dataset_status(self, employee_id, full_name, num_images):
        """Update dataset status in the database"""
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            current_date = datetime.now().strftime("%d-%m-%Y")
            
            # First update the employees table
            cursor.execute('''
            UPDATE employees 
            SET Phone = ?
            WHERE Employee_ID = ?
            ''', (full_name, employee_id))
            
            # Then add or update the datasets table
            cursor.execute('''
            INSERT OR REPLACE INTO datasets 
            (Employee_ID, full_name, number_of_images, created_date)
            VALUES (?, ?, ?, ?)
            ''', (employee_id, full_name, str(num_images), current_date))
            
            conn.commit()
            conn.close()
            print(f"Updated dataset status for employee {employee_id}")
        except Exception as e:
            print(f"Error updating dataset status: {e}")
            raise

    def update_training_status(self, employee_id, full_name, num_images):
        conn = sqlite3.connect(self.db_file)
        cursor = conn.cursor()
        current_date = datetime.now().strftime("%d-%m-%Y")
        
        cursor.execute('''
        INSERT INTO training (Employee_ID, full_name, number_of_trained_images, trained_date)
        VALUES (?, ?, ?, ?)
        ''', (employee_id, full_name, str(num_images), current_date))
        
        cursor.execute('''
        UPDATE employees SET Phone = ?
        WHERE Employee_ID = ?
        ''', (full_name, employee_id))
        
        conn.commit()
        conn.close()

    def verify_login(self, username, password):
        conn = sqlite3.connect(self.db_file)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ? AND password = ?", 
                      (username, password))
        user = cursor.fetchone()
        conn.close()
        return bool(user)

    def get_all_employees(self):
        """Get all employees from the database"""
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            # First, check if the employees table exists
            cursor.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name='employees'
            """)
            if not cursor.fetchone():
                print("Employees table does not exist")
                return []
            
            # Get all employees
            cursor.execute("SELECT * FROM employees")
            
            employees = cursor.fetchall()
            if employees:
                print(f"Found {len(employees)} employees")
            else:
                print("No employees found")
            
            conn.close()
            return employees
        except Exception as e:
            print(f"Error getting employees: {e}")
            if conn:
                conn.close()
            return []

    def log_attendance(self, employee_id, timestamp):
        """Log attendance for an employee"""
        try:
            # Get current date
            date = timestamp.strftime('%Y-%m-%d')
            time = timestamp.strftime('%I:%M:%S %p')
            
            # Get last record for today
            last_record = self.get_last_attendance_record(employee_id, date)
            
            # Determine status (in/out)
            status = 'out' if last_record and last_record[2] == 'in' else 'in'
            
            # Insert new record
            query = """
                INSERT INTO attendance (Employee_ID, Date, Check_In, Check_Out, Idle_Time_Minutes)
                VALUES (?, ?, ?, ?, ?)
            """
            self.cursor.execute(query, (employee_id, date, time, "", 0))
            self.conn.commit()
            return True
        except Exception as e:
            print(f"Error logging attendance: {e}")
            return False

    def update_employee_dataset_status(self, employee_id, status):
        """Update the dataset availability status for an employee"""
        conn = None
        try:
            print(f"\nStarting database update for employee {employee_id}")
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            # Get employee details first
            cursor.execute("SELECT * FROM employees WHERE Employee_ID = ?", (employee_id,))
            employee = cursor.fetchone()
            if not employee:
                print(f"Employee {employee_id} not found in database")
                return False
            
            print(f"Found employee: {employee}")
            print(f"Current dataset status: {employee[3]}")
            
            # Update employees table
            cursor.execute('''
            UPDATE employees 
            SET Phone = ?
            WHERE Employee_ID = ?
            ''', (status, employee_id))
            
            print(f"Updated employees table. Rows affected: {cursor.rowcount}")
            
            # Update datasets table
            current_date = datetime.now().strftime("%d-%m-%Y")
            cursor.execute('''
            INSERT OR REPLACE INTO datasets 
            (Employee_ID, full_name, number_of_images, created_date)
            VALUES (?, ?, ?, ?)
            ''', (employee_id, employee[2], "5", current_date))
            
            print(f"Updated datasets table. Rows affected: {cursor.rowcount}")
            
            # Commit changes
            conn.commit()
            print("Database changes committed")
            
            # Verify the update
            cursor.execute("""
            SELECT e.*, d.number_of_images 
            FROM employees e 
            LEFT JOIN datasets d ON e.Employee_ID = d.Employee_ID 
            WHERE e.Employee_ID = ?
            """, (employee_id,))
            result = cursor.fetchone()
            
            if result:
                print(f"\nVerification results:")
                print(f"Employee ID: {result[0]}")
                print(f"Name: {result[2]}")
                print(f"Dataset Status: {result[3]}")
                print(f"Number of Images: {result[-1]}")
                
                if result[3] == 'TRUE':
                    print("✓ Database update verified successfully")
                    return True
                else:
                    print("✗ Database update verification failed")
                    print(f"Expected 'TRUE', got '{result[3]}'")
                    return False
            else:
                print("✗ Failed to verify update - employee not found after update")
                return False
            
        except Exception as e:
            print(f"\n✗ Error updating dataset status: {e}")
            if conn:
                try:
                    conn.rollback()
                    print("Database changes rolled back")
                except:
                    print("Failed to rollback changes")
            return False
            
        finally:
            if conn:
                conn.close()
                print("Database connection closed")

    def get_last_attendance_record(self, employee_id, date):
        """Get the last attendance record for an employee on a specific date"""
        try:
            query = """
                SELECT * FROM attendance 
                WHERE Employee_ID = ? AND Date = ?
                ORDER BY Check_In DESC LIMIT 1
            """
            self.cursor.execute(query, (employee_id, date))
            return self.cursor.fetchone()
        except Exception as e:
            print(f"Error getting last attendance record: {e}")
            return None

    def log_work_activity(self, employee_id, task_name, start_time, status="in_progress", notes=None):
        """Log a new work activity"""
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            cursor.execute("""
            INSERT INTO work_activity (Employee_ID, Date, Task_Name, Start_Time, Status, End_Time, Notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (employee_id, datetime.now().strftime("%Y-%m-%d"), task_name, start_time, status, "", notes))
            
            activity_id = cursor.lastrowid
            conn.commit()
            conn.close()
            return activity_id
        except Exception as e:
            print(f"Error logging work activity: {e}")
            return None

    def update_work_activity(self, activity_id, end_time, status, completion_rate=None):
        """Update work activity status and completion"""
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            cursor.execute("""
            UPDATE work_activity 
            SET End_Time = ?, Status = ?, Completion_Rate = ?
            WHERE ID = ?
            """, (end_time, status, completion_rate, activity_id))
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Error updating work activity: {e}")
            return False

    def calculate_productivity_metrics(self, employee_id, date):
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            # Get attendance data
            cursor.execute('''
            SELECT Check_In, Check_Out, Idle_Time
            FROM attendance
            WHERE Employee_ID = ? AND Date = ?
            ''', (employee_id, date))
            attendance = cursor.fetchone()
            
            # Get work activities
            cursor.execute('''
            SELECT Task_Name, Status, Productivity_Score
            FROM work_activity
            WHERE Employee_ID = ? AND Date = ?
            ''', (employee_id, date))
            activities = cursor.fetchall()
            
            if not attendance or not activities:
                return 0.0, 0, 0
            
            # Calculate metrics
            total_tasks = len(activities)
            completed_tasks = sum(1 for _, status, _ in activities if status == 'Completed')
            avg_productivity = sum(score for _, _, score in activities) / total_tasks if total_tasks > 0 else 0
            
            # Calculate productivity score
            productivity_score = (avg_productivity * 0.4 +  # Task productivity
                                (completed_tasks / total_tasks) * 0.3 +  # Task completion rate
                                (1 - (attendance[2] / (8 * 60))) * 0.3)  # Idle time factor
            
            # Store metrics
            cursor.execute("""
            INSERT INTO productivity_metrics (
                Employee_ID, Date, Productivity_Score, Task_Completion_Rate,
                Active_Time, Break_Time, Overtime_Minutes
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                employee_id, date, productivity_score, avg_productivity,
                attendance[2], attendance[1], 0  # overtime calculation can be added later
            ))
            
            conn.commit()
            conn.close()
            return productivity_score, total_tasks, completed_tasks
        except Exception as e:
            print(f"Error calculating productivity metrics: {e}")
            return 0.0, 0, 0

    def generate_recommendations(self, employee_id, date):
        """Generate recommendations based on productivity metrics"""
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            # Get productivity metrics
            cursor.execute("""
            SELECT Productivity_Score, Task_Completion_Rate, Active_Time, Break_Time
            FROM productivity_metrics
            WHERE Employee_ID = ? AND Date = ?
            """, (employee_id, date))
            
            metrics = cursor.fetchone()
            if not metrics:
                return []
                
            recommendations = []
            
            # Analyze metrics and generate recommendations
            if metrics[0] < 70:  # Low productivity score
                recommendations.append({
                    'type': 'time_management',
                    'text': 'Consider using time management techniques like Pomodoro to improve focus and productivity.'
                })
                
            if metrics[1] < 80:  # Low task completion rate
                recommendations.append({
                    'type': 'skill_training',
                    'text': 'Task completion rate is below target. Consider additional training or process optimization.'
                })
                
            if metrics[3] > 120:  # High break time (more than 2 hours)
                recommendations.append({
                    'type': 'break_optimization',
                    'text': 'Break time is higher than recommended. Try to optimize break intervals.'
                })
                
            # Store recommendations
            for rec in recommendations:
                cursor.execute("""
                INSERT INTO recommendations (
                    Employee_ID, Date, Recommendation_Type, Recommendation_Text
                ) VALUES (?, ?, ?, ?)
                """, (employee_id, date, rec['type'], rec['text']))
            
            conn.commit()
            conn.close()
            return recommendations
        except Exception as e:
            print(f"Error generating recommendations: {e}")
            return []

    def get_productivity_report(self, employee_id, start_date=None, end_date=None):
        """Get comprehensive productivity report for an employee"""
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            if not start_date:
                start_date = datetime.now().strftime("%Y-%m-%d")
            if not end_date:
                end_date = start_date
                
            # Get productivity metrics
            cursor.execute("""
            SELECT Date, Productivity_Score, Task_Completion_Rate, 
                   Active_Time, Break_Time, Overtime_Minutes
            FROM productivity_metrics
            WHERE Employee_ID = ? AND Date BETWEEN ? AND ?
            ORDER BY Date DESC
            """, (employee_id, start_date, end_date))
            
            metrics = cursor.fetchall()
            
            # Get work activities
            cursor.execute("""
            SELECT Task_Name, Start_Time, End_Time, Status, Completion_Rate
            FROM work_activity
            WHERE Employee_ID = ? AND DATE(Start_Time) BETWEEN ? AND ?
            ORDER BY Start_Time DESC
            """, (employee_id, start_date, end_date))
            
            activities = cursor.fetchall()
            
            # Get recommendations
            cursor.execute("""
            SELECT Recommendation_Type, Recommendation_Text, Date
            FROM recommendations
            WHERE Employee_ID = ? AND Date BETWEEN ? AND ?
            ORDER BY Date DESC
            """, (employee_id, start_date, end_date))
            
            recommendations = cursor.fetchall()
            
            conn.close()
            
            return {
                'metrics': metrics,
                'activities': activities,
                'recommendations': recommendations
            }
        except Exception as e:
            print(f"Error getting productivity report: {e}")
            return None

    def get_employee(self, employee_id):
        """Get employee details by ID"""
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT * FROM employees 
                WHERE Employee_ID = ?
            """, (employee_id,))
            
            employee = cursor.fetchone()
            conn.close()
            return employee
        except Exception as e:
            print(f"Error getting employee: {str(e)}")
            return None

    def add_work_activity(self, employee_id, date, task_name, start_time, end_time, status, report_text, productivity_score):
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            cursor.execute('''
            INSERT INTO work_activity (
                Employee_ID, Date, Task_Name, Start_Time, End_Time, 
                Status, Report_Text, Productivity_Score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (employee_id, date, task_name, start_time, end_time, status, report_text, productivity_score))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Error adding work activity: {e}")
            return False

    def update_work_activity_table(self):
        """Update the work_activity table to add missing columns if they don't exist"""
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            # Check if Report_Text column exists
            cursor.execute("PRAGMA table_info(work_activity)")
            columns = [column[1] for column in cursor.fetchall()]
            
            # Add Report_Text column if it doesn't exist
            if 'Report_Text' not in columns:
                cursor.execute('ALTER TABLE work_activity ADD COLUMN Report_Text TEXT')
                print("Added Report_Text column to work_activity table")
            
            # Add Productivity_Score column if it doesn't exist
            if 'Productivity_Score' not in columns:
                cursor.execute('ALTER TABLE work_activity ADD COLUMN Productivity_Score REAL')
                print("Added Productivity_Score column to work_activity table")
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Error updating work_activity table: {e}")
            return False 