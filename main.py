import cv2
import numpy as np
import face_recognition
from datetime import datetime, timedelta
import pyttsx3
import threading
from database import Database
import tkinter as tk
from tkinter import ttk, messagebox
import customtkinter as ctk
from PIL import Image, ImageTk
import os
import time
import traceback
import signal
import sqlite3
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from nltk import word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from nlp_module import extract_tasks, summarize_report, detect_sentiment, get_productivity_score

class CVModule:
    """Computer Vision Module for face recognition"""
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        # Adjust tolerance for face comparison (lower = more strict)
        self.recognition_tolerance = 0.5
        
    def detect_faces(self, frame):
        """Detect faces in frame using HOG-based detector"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Use HOG-based detector for better performance
        return face_recognition.face_locations(rgb_frame, model="hog", number_of_times_to_upsample=1)
        
    def encode_face(self, image):
        """Generate face encoding from image"""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Detect face locations first
        face_locations = face_recognition.face_locations(rgb_image, model="hog")
        if not face_locations:
            return None
        # Generate encoding using the first (largest) face found
        encodings = face_recognition.face_encodings(rgb_image, face_locations)
        return encodings[0] if encodings else None
        
    def compare_faces(self, face_encoding):
        """Compare face encoding with known faces"""
        if not self.known_face_encodings or face_encoding is None:
            return None, None
            
        # Compare with all known faces
        matches = face_recognition.compare_faces(
            self.known_face_encodings, 
            face_encoding,
            tolerance=self.recognition_tolerance
        )
        
        if True not in matches:
            return None, None
            
        # Calculate face distances for better matching
        face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
        best_match_index = np.argmin(face_distances)
        
        if matches[best_match_index]:
            confidence = 1 - face_distances[best_match_index]
            return self.known_face_names[best_match_index], confidence
            
        return None, None

class AttendanceSystem:
    def __init__(self):
        self.db = Database()
        self.cv_module = CVModule()
        
        self.setup_voice()
        self.current_employee = None
        self.is_capturing = False
        self.cap = None
        self.video_label = None
        self.recognition_cooldown = False
        self.last_recognition_time = None
        self.voice_lock = threading.Lock()
        
        # Create necessary directories
        os.makedirs("datasets", exist_ok=True)
        os.makedirs("models", exist_ok=True)
        os.makedirs("cache", exist_ok=True)
        os.makedirs("reports", exist_ok=True)
        
        # Initialize the main window
        self.root = ctk.CTk()
        self.root.title("AI-Based Employee Monitoring System")
        self.root.geometry("1400x900")
        
        # Set the theme and colors
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        
        # Custom colors
        self.colors = {
            'primary': '#1f538d',
            'secondary': '#14375e',
            'accent': '#00a8e8',
            'text': '#ffffff',
            'success': '#28a745',
            'warning': '#ffc107',
            'error': '#dc3545',
            'background': '#1a1a1a'
        }
        
        # Configure fonts
        self.fonts = {
            'header': ("Roboto", 24, "bold"),
            'subheader': ("Roboto", 18, "bold"),
            'normal': ("Roboto", 12),
            'small': ("Roboto", 10)
        }
        
        # Start with main screen
        self.show_main_screen()
        
    def load_known_faces(self):
        """Load known face encodings from the database"""
        try:
            self.cv_module.known_face_encodings = []
            self.cv_module.known_face_names = []
            
            employees = self.db.get_all_employees()
            if not employees:
                print("No employees found in database")
                return
            
            print(f"Loading faces for {len(employees)} employees")
            for employee in employees:
                employee_id = str(employee[0])
                dataset_path = f"datasets/{employee_id}"
                print(f"Processing employee {employee_id}")
                
                if os.path.exists(dataset_path):
                    image_path = os.path.join(dataset_path, "face.jpg")
                    if os.path.exists(image_path):
                        try:
                            print(f"Loading image: {image_path}")
                            image = face_recognition.load_image_file(image_path)
                            face_encodings = face_recognition.face_encodings(image)
                            
                            if face_encodings:
                                self.cv_module.known_face_encodings.append(face_encodings[0])
                                self.cv_module.known_face_names.append(employee_id)
                                print(f"Successfully added face encoding for employee {employee_id}")
                            else:
                                print(f"No face found in {image_path}")
                        except Exception as e:
                            print(f"Error loading face from {image_path}: {e}")
                else:
                    print(f"Dataset path not found: {dataset_path}")
            
            print(f"Total known faces loaded: {len(self.cv_module.known_face_encodings)}")
            
        except Exception as e:
            print(f"Error loading known faces: {e}")
        
    def setup_voice(self):
        """Configure text-to-speech engine"""
        try:
            self.engine = pyttsx3.init()
            voices = self.engine.getProperty('voices')
            self.engine.setProperty('voice', voices[1].id if len(voices) > 1 else voices[0].id)
            self.engine.setProperty('rate', 150)
        except Exception as e:
            print(f"Error setting up voice: {e}")
            self.engine = None
        
    def speak(self, text):
        """Speak the given text"""
        if self.engine is None:
            print(f"Voice feedback: {text}")
            return
            
        def speak_with_lock():
            with self.voice_lock:
                try:
                    self.engine.say(text)
                    self.engine.runAndWait()
                except Exception as e:
                    print(f"Voice feedback: {text}")
                    print(f"Error speaking: {e}")
        
        threading.Thread(target=speak_with_lock).start()
        
    def show_main_screen(self):
        """Display the main application screen"""
        # Clear existing widgets
        for widget in self.root.winfo_children():
            widget.destroy()
            
        # Create main container
        container = ctk.CTkFrame(self.root, fg_color=self.colors['background'])
        container.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Header
        header_frame = ctk.CTkFrame(container, fg_color="transparent")
        header_frame.pack(fill="x", pady=(0, 20))
        
        header = ctk.CTkLabel(
            header_frame, 
            text="Employee Monitoring Dashboard", 
            font=self.fonts['header'],
            text_color=self.colors['text']
        )
        header.pack(side="left")
        
        # Create main content area with two columns
        content_frame = ctk.CTkFrame(container, fg_color="transparent")
        content_frame.pack(fill="both", expand=True)
        
        # Left panel for video feed
        left_panel = ctk.CTkFrame(content_frame, fg_color=self.colors['secondary'])
        left_panel.pack(side="left", fill="both", expand=True, padx=10)
        
        video_header = ctk.CTkLabel(
            left_panel,
            text="Face Recognition Feed",
            font=self.fonts['subheader'],
            text_color=self.colors['text']
        )
        video_header.pack(pady=10)
        
        # Video frame with border
        video_frame = ctk.CTkFrame(
            left_panel,
            fg_color=self.colors['primary'],
            border_width=2,
            border_color=self.colors['accent']
        )
        video_frame.pack(pady=10, padx=10, fill="both", expand=True)
        
        self.video_label = tk.Label(video_frame, bg=self.colors['primary'])
        self.video_label.pack(pady=10, expand=True)
        
        # Right panel for controls
        right_panel = ctk.CTkFrame(content_frame, fg_color=self.colors['secondary'])
        right_panel.pack(side="right", fill="both", padx=10)
        
        controls_header = ctk.CTkLabel(
            right_panel,
            text="Controls",
            font=self.fonts['subheader'],
            text_color=self.colors['text']
        )
        controls_header.pack(pady=10)
        
        # Control buttons with consistent styling
        button_style = {
            'font': self.fonts['normal'],
            'fg_color': self.colors['accent'],
            'hover_color': self.colors['primary'],
            'corner_radius': 10,
            'border_width': 1,
            'border_color': self.colors['accent'],
            'width': 200
        }
        
        ctk.CTkButton(
            right_panel,
            text="Start Recognition",
            command=self.start_recognition,
            **button_style
        ).pack(pady=5)
        
        ctk.CTkButton(
            right_panel,
            text="Stop Recognition",
            command=self.stop_recognition,
            **button_style
        ).pack(pady=5)
        
        ctk.CTkButton(
            right_panel,
            text="Register New Employee",
            command=self.show_registration_screen,
            **button_style
        ).pack(pady=5)
        
        ctk.CTkButton(
            right_panel,
            text="View Reports",
            command=self.show_reports,
            **button_style
        ).pack(pady=5)
        
        ctk.CTkButton(
            right_panel,
            text="View Attendance",
            command=self.show_attendance_records,
            **button_style
        ).pack(pady=5)
        
        # Add new button for generating custom report
        ctk.CTkButton(
            right_panel,
            text="Add New Report",
            command=self.show_work_activity_form,
            **button_style
        ).pack(pady=5)
        
        # Status section
        status_frame = ctk.CTkFrame(
            right_panel,
            fg_color=self.colors['primary'],
            border_width=2,
            border_color=self.colors['accent']
        )
        status_frame.pack(pady=20, padx=10, fill="x")
        
        status_header = ctk.CTkLabel(
            status_frame,
            text="Status",
            font=self.fonts['subheader'],
            text_color=self.colors['text']
        )
        status_header.pack(pady=5)
        
        self.status_label = ctk.CTkLabel(
            status_frame,
            text="System Ready",
            font=self.fonts['normal'],
            text_color=self.colors['text']
        )
        self.status_label.pack(pady=10)
        
        # Load known faces before showing main screen
        self.load_known_faces()
        
    def start_recognition(self):
        """Start the face recognition process"""
        if not self.is_capturing:
            # Reload known faces before starting recognition
            self.load_known_faces()
            if not self.cv_module.known_face_encodings:
                messagebox.showwarning("Warning", "No registered faces found. Please register an employee first.")
                return
                
            self.is_capturing = True
            self.cap = cv2.VideoCapture(0)
            self.update_video_feed()
            self.speak("Face recognition started")
            self.recognition_cooldown = False
            self.last_recognition_time = None
            
    def stop_recognition(self):
        """Stop the face recognition process"""
        self.is_capturing = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            self.video_label.configure(image='')  # Clear the video label
            self.status_label.configure(text="Recognition stopped")
            print("Face recognition stopped")
            
    def update_video_feed(self):
        """Update the video feed display"""
        if self.is_capturing and self.cap is not None and self.video_label is not None and self.video_label.winfo_exists():
            ret, frame = self.cap.read()
            if ret:
                # Process frame for face recognition
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_locations = self.cv_module.detect_faces(rgb_frame)
                
                # Draw rectangles around faces
                for (top, right, bottom, left) in face_locations:
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                
                # Convert frame for display
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
                
                # Process face recognition
                if face_locations and not self.recognition_cooldown:
                    self.process_face_recognition(rgb_frame, face_locations)
                
            # Schedule next update only if still capturing
            if self.is_capturing:
                self.root.after(10, self.update_video_feed)
            
    def process_face_recognition(self, rgb_frame, face_locations):
        """Process face recognition for the current frame"""
        try:
            if not self.cv_module.known_face_encodings:
                print("No known faces loaded")
                self.status_label.configure(text="No registered faces found in database")
                return
            
            # Get face encoding for the detected face
            face_encoding = face_recognition.face_encodings(rgb_frame, face_locations)[0]
            
            # Compare with known faces
            employee_id, confidence = self.cv_module.compare_faces(face_encoding)
            
            if employee_id and confidence:
                # If we're in cooldown, just return
                if self.recognition_cooldown:
                    return
                    
                print(f"Face matched with employee {employee_id} (confidence: {confidence:.2f})")
                
                # Get employee details
                employee = self.db.get_employee(employee_id)
                if employee:
                    current_time = datetime.now()
                    current_date = current_time.strftime('%d-%m-%Y')
                    
                    # Get current attendance status
                    status = self.db.get_attendance_status(employee_id)
                    
                    if status == "in":
                        # First entry of the day
                        self.db.mark_attendance(employee_id, "in")
                        message = f"Welcome {employee[2]}! Entry logged at {current_time.strftime('%I:%M %p')}"
                        self.current_employee = employee_id
                    elif status == "out":
                        # Marking exit
                        self.db.mark_attendance(employee_id, "out")
                        message = f"Goodbye {employee[2]}! Exit logged at {current_time.strftime('%I:%M %p')}"
                        self.current_employee = None
                    else:
                        # Already marked for the day
                        message = f"Hello {employee[2]}! Your attendance is already logged for today."
                        self.current_employee = employee_id
                        
                    # Update status and speak message only if not in cooldown
                    self.status_label.configure(text=f"{message} (Confidence: {confidence:.2%})")
                    self.speak(message)
                    
                    # Set cooldown for 5 seconds
                    self.recognition_cooldown = True
                    self.last_recognition_time = current_time
                    self.root.after(5000, self.reset_recognition_cooldown)
                    return
            
            # Face not recognized (only show message if not in cooldown)
            if not self.recognition_cooldown:
                print("Face detected but not recognized")
                self.recognition_cooldown = True
                self.root.after(3000, self.reset_recognition_cooldown)
                unknown_message = "Unknown person detected. Please register first."
                self.status_label.configure(text=unknown_message)
                self.speak(unknown_message)
                
        except Exception as e:
            print(f"Error in face recognition: {e}")
            traceback.print_exc()
            self.status_label.configure(text=f"Recognition error: {str(e)}")
        
    def reset_recognition_cooldown(self):
        """Reset the recognition cooldown"""
        self.recognition_cooldown = False
        self.last_recognition_time = None
        
    def show_registration_screen(self):
        """Show the employee registration screen"""
        # Stop video capture if running
        self.stop_recognition()
        
        registration_window = ctk.CTkToplevel(self.root)
        registration_window.title("Register New Employee")
        registration_window.geometry("600x500")
        registration_window.configure(fg_color=self.colors['background'])
        registration_window.grab_set()  # Make the window modal
        
        # Create main frame
        main_frame = ctk.CTkFrame(
            registration_window,
            fg_color=self.colors['secondary'],
            border_width=2,
            border_color=self.colors['accent']
        )
        main_frame.pack(fill="both", expand=True, padx=30, pady=30)
        
        # Header
        header = ctk.CTkLabel(
            main_frame,
            text="Employee Registration",
            font=self.fonts['header'],
            text_color=self.colors['text']
        )
        header.pack(pady=20)
        
        # Form fields
        fields = [
            ('Employee ID', 'Required', 'entry'),
            ('First Name', 'Required', 'entry'),
            ('Last Name', 'Required', 'entry'),
            ('Phone', 'Required', 'entry'),
            ('Department', 'Select Department', 'dropdown', ['IT', 'HR', 'Finance', 'Marketing'])
        ]
        
        self.registration_vars = {}
        
        for field_info in fields:
            field, hint, field_type, *options = field_info
            
            frame = ctk.CTkFrame(main_frame, fg_color="transparent")
            frame.pack(fill="x", pady=15)
            
            label = ctk.CTkLabel(
                frame,
                text=field,
                font=self.fonts['normal'],
                text_color=self.colors['text']
            )
            label.pack(side="left", padx=20)
            
            var = tk.StringVar()
            self.registration_vars[field] = var
            
            if field_type == 'entry':
                entry = ctk.CTkEntry(
                    frame,
                    textvariable=var,
                    placeholder_text=hint,
                    font=self.fonts['normal'],
                    border_color=self.colors['accent'],
                    border_width=2,
                    corner_radius=10,
                    width=300
                )
                entry.pack(side="right", expand=True, fill="x", padx=20)
            elif field_type == 'dropdown':
                dropdown = ctk.CTkOptionMenu(
                    frame,
                    variable=var,
                    values=options[0],
                    font=self.fonts['normal'],
                    fg_color=self.colors['primary'],
                    button_color=self.colors['accent'],
                    button_hover_color=self.colors['primary'],
                    width=300
                )
                dropdown.pack(side="right", expand=True, fill="x", padx=20)
        
        # Register button
        register_button = ctk.CTkButton(
            main_frame,
            text="Register & Capture Face",
            command=lambda: self.register_employee(registration_window),
            font=self.fonts['subheader'],
            fg_color=self.colors['accent'],
            hover_color=self.colors['primary'],
            corner_radius=10,
            border_width=2,
            border_color=self.colors['accent'],
            height=40,
            width=200
        )
        register_button.pack(pady=30)
        
    def register_employee(self, registration_window):
        """Register a new employee and capture face data"""
        try:
            # Get form data
            employee_id = self.registration_vars['Employee ID'].get().strip()
            first_name = self.registration_vars['First Name'].get().strip()
            last_name = self.registration_vars['Last Name'].get().strip()
            phone = self.registration_vars['Phone'].get().strip()
            department = self.registration_vars['Department'].get().strip()
            
            # Validate required fields
            required_fields = ['Employee ID', 'First Name', 'Last Name', 'Phone', 'Department']
            missing_fields = [field for field in required_fields 
                             if not self.registration_vars[field].get().strip()]
            
            if missing_fields:
                messagebox.showerror("Error", 
                                   f"Please fill in all required fields: {', '.join(missing_fields)}")
                return
            
            # Validate employee ID format (numeric only, matching sample data)
            if not employee_id.isdigit():
                messagebox.showerror("Error", "Employee ID must contain only numbers!")
                return
            
            # Create employee data
            employee_data = [
                employee_id,      # Employee_ID
                first_name,       # First_Name
                last_name,        # Last_Name
                phone,           # Phone
                department       # Department
            ]
            
            # Create dataset directory
            dataset_path = f"datasets/{employee_id}"
            os.makedirs(dataset_path, exist_ok=True)
            
            # Add to database
            try:
                self.db.add_employee(employee_data)
                # Close registration window and start face capture
                registration_window.destroy()
                self.capture_face_images(employee_id)
            except Exception as e:
                if "Employee ID already exists" in str(e):
                    messagebox.showerror("Error", "This Employee ID is already registered!")
                else:
                    messagebox.showerror("Error", f"Failed to add employee to database: {str(e)}")
                
        except Exception as e:
            messagebox.showerror("Error", f"Registration failed: {str(e)}")
        
    def capture_face_images(self, employee_id):
        """Capture and process a single face image for employee registration"""
        cap = None
        try:
            # Initialize camera with DirectShow backend for better Windows compatibility
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                messagebox.showerror("Error", "Could not open camera. Please check if camera is connected.")
                return

            # Set camera properties
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)

            # Create capture window
            capture_window = ctk.CTkToplevel(self.root)
            capture_window.title("Face Registration")
            capture_window.geometry("800x700")
            capture_window.configure(fg_color=self.colors['background'])
            capture_window.grab_set()

            # Main container
            main_frame = ctk.CTkFrame(
                capture_window,
                fg_color=self.colors['secondary'],
                border_width=2,
                border_color=self.colors['accent']
            )
            main_frame.pack(fill="both", expand=True, padx=20, pady=20)

            # Header
            header = ctk.CTkLabel(
                main_frame,
                text="Face Registration",
                font=self.fonts['header'],
                text_color=self.colors['text']
            )
            header.pack(pady=10)

            # Instructions
            instructions = ctk.CTkLabel(
                main_frame,
                text="Please follow these guidelines:\n\n" +
                     "1. Look directly at the camera\n" +
                     "2. Ensure your face is well-lit\n" +
                     "3. Keep your face centered in the frame\n" +
                     "4. Stay still during capture",
                font=self.fonts['normal'],
                text_color=self.colors['text']
            )
            instructions.pack(pady=10)

            # Video display frame
            video_frame = ctk.CTkFrame(
                main_frame,
                fg_color=self.colors['primary'],
                border_width=2,
                border_color=self.colors['accent']
            )
            video_frame.pack(pady=10, padx=20, fill="both", expand=True)

            video_label = tk.Label(video_frame)
            video_label.pack(expand=True, pady=10)

            # Status section
            status_frame = ctk.CTkFrame(
                main_frame,
                fg_color=self.colors['primary'],
                border_width=2,
                border_color=self.colors['accent']
            )
            status_frame.pack(pady=10, padx=20, fill="x")

            status_label = ctk.CTkLabel(
                status_frame,
                text="Preparing camera...",
                font=self.fonts['normal'],
                text_color=self.colors['text']
            )
            status_label.pack(pady=10)

            def update_preview():
                if cap is None or not cap.isOpened():
                    return
                
                ret, frame = cap.read()
                if not ret:
                    return

                # Convert to RGB for face detection
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Detect faces using face_recognition
                face_locations = face_recognition.face_locations(rgb_frame, model="hog")
                
                for (top, right, bottom, left) in face_locations:
                    # Draw rectangle around face
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                    
                    # Calculate face position relative to center
                    frame_center_x = frame.shape[1] / 2
                    frame_center_y = frame.shape[0] / 2
                    face_center_x = (left + right) / 2
                    face_center_y = (top + bottom) / 2
                    
                    # Check if face is centered
                    x_centered = abs(face_center_x - frame_center_x) < frame.shape[1] * 0.1
                    y_centered = abs(face_center_y - frame_center_y) < frame.shape[0] * 0.1
                    
                    if x_centered and y_centered:
                        status_label.configure(text="Face detected and centered. Press SPACE to capture.")
                    else:
                        status_label.configure(text="Please center your face in the frame.")
                
                if not face_locations:
                    status_label.configure(text="No face detected. Please look at the camera.")

                # Convert frame for display
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                imgtk = ImageTk.PhotoImage(image=img)
                video_label.imgtk = imgtk
                video_label.configure(image=imgtk)
                
                # Schedule next update
                if not getattr(capture_window, 'capture_complete', False):
                    capture_window.after(10, update_preview)

            def capture_image(event=None):
                if cap is None or not cap.isOpened():
                    return

                ret, frame = cap.read()
                if not ret:
                    messagebox.showerror("Error", "Failed to capture image")
                    return

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_locations = face_recognition.face_locations(rgb_frame, model="hog")

                if not face_locations:
                    status_label.configure(text="No face detected. Please try again.")
                    return

                # Ensure the datasets directory exists
                dataset_path = f"datasets/{employee_id}"
                os.makedirs(dataset_path, exist_ok=True)
                
                # Save the image
                image_path = f"datasets/{employee_id}/face.jpg"
                cv2.imwrite(image_path, frame)
                
                # Process the captured image
                try:
                    # Get employee name
                    employee = self.db.get_employee_details(employee_id)
                    if not employee:
                        raise Exception("Employee not found in database")
                    
                    full_name = f"{employee[1]} {employee[2]}"
                    
                    # Update database with dataset status
                    self.db.update_employee_dataset_status(employee_id, "TRUE")
                    
                    # Load and verify the face encoding
                    image = face_recognition.load_image_file(image_path)
                    face_encodings = face_recognition.face_encodings(image)
                    
                    if face_encodings:
                        # Add to known faces
                        self.cv_module.known_face_encodings.append(face_encodings[0])
                        self.cv_module.known_face_names.append(str(employee_id))
                        
                        messagebox.showinfo("Success", 
                                          "Registration complete! Face encoding saved.",
                                          master=self.root)
                        
                        self.status_label.configure(text="Registration successful. Face encoding ready.")
                        self.speak(f"Welcome {full_name}! Registration complete.")
                        
                        # Set flag to stop preview updates
                        capture_window.capture_complete = True
                        
                        # Close the capture window
                        capture_window.destroy()
                    else:
                        raise Exception("No face encoding could be generated")
                    
                except Exception as e:
                    print(f"Error processing image: {str(e)}")
                    traceback.print_exc()
                    status_label.configure(text="Error processing image. Please try again.")
                    # Clean up failed image
                    if os.path.exists(image_path):
                        os.remove(image_path)

            # Bind space bar to capture
            capture_window.bind('<space>', capture_image)
            
            # Start preview
            update_preview()
            
            def on_closing():
                if cap is not None:
                    cap.release()
                capture_window.destroy()
            
            capture_window.protocol("WM_DELETE_WINDOW", on_closing)
            
        except Exception as e:
            print(f"Error in face capture: {str(e)}")
            traceback.print_exc()
            messagebox.showerror("Error", f"Face capture error: {str(e)}")
            if cap is not None:
                cap.release()
        
    def process_captured_images(self):
        try:
            # Close capture window before processing
            capture_window.destroy()
            
            # Create processing window
            processing_window = ctk.CTkToplevel(self.root)
            processing_window.title("Processing Images")
            processing_window.geometry("400x200")
            processing_window.configure(fg_color=self.colors['background'])
            processing_window.grab_set()
            
            # Processing status
            processing_status = ctk.CTkLabel(
                processing_window,
                text="Processing images...",
                font=self.fonts['subheader'],
                text_color=self.colors['text']
            )
            processing_status.pack(pady=20)
            
            # Process each image
            successful_encodings = []
            
            for i, image_path in enumerate(captured_images):
                try:
                    print(f"Processing image {i+1}: {image_path}")
                    # Load image
                    image = cv2.imread(image_path)
                    if image is None:
                        print(f"Failed to load image: {image_path}")
                        continue
                    
                    # Convert to RGB
                    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    print(f"Image shape: {rgb_image.shape}")
                    
                    # Detect face using HOG
                    face_locations = face_recognition.face_locations(rgb_image, model="hog")
                    print(f"Found {len(face_locations)} faces in image {i+1}")
                    
                    if not face_locations:
                        print(f"No face found in image {i+1}")
                        continue
                    
                    # Get face encoding
                    face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
                    print(f"Generated {len(face_encodings)} encodings for image {i+1}")
                    
                    if face_encodings:
                        successful_encodings.append(face_encodings[0])
                        print(f"Successfully encoded image {i+1}")
                        processing_status.configure(text=f"Processed image {i+1}/{len(captured_images)}")
                        processing_window.update_idletasks()
                    else:
                        print(f"Failed to generate encoding for image {i+1}")
                    
                except Exception as e:
                    print(f"Error processing image {i+1}: {str(e)}")
                    traceback.print_exc()
                    continue
            
            print(f"\nProcessing complete. {len(successful_encodings)} successful encodings out of {len(captured_images)} images")
            
            if successful_encodings:
                # Update database first
                print("Updating database with dataset status")
                self.db.update_employee_dataset_status(employee_id, "TRUE")
                
                # Update known faces
                print("Updating known faces in CV module")
                self.cv_module.known_face_encodings.extend(successful_encodings)
                self.cv_module.known_face_names.extend([employee_id] * len(successful_encodings))
                
                # Get employee name
                employee = self.db.get_employee(employee_id)
                employee_name = employee[2] if employee else "New Employee"
                
                print("Registration process complete")
                
                # Show success message
                messagebox.showinfo("Success", 
                                  f"Registration complete!\n{len(successful_encodings)} face encodings saved.",
                                  master=self.root)
                
                self.status_label.configure(text=f"Registration successful. {len(successful_encodings)} face encodings ready.")
                self.speak(f"Welcome {employee_name}! Registration complete.")
                
            else:
                print("No successful encodings generated")
                processing_status.configure(text="Processing failed. Please try again.")
                
            # Close processing window
            processing_window.destroy()
            
        except Exception as e:
            print(f"Error in processing: {str(e)}")
            traceback.print_exc()
            messagebox.showerror("Error", f"Registration failed: {str(e)}")
            if processing_window:
                processing_window.destroy()

    def show_reports(self):
        # Create report window using customtkinter
        report_window = ctk.CTkToplevel(self.root)
        report_window.title("Employee Performance Report")
        report_window.geometry("1000x800")
        report_window.configure(fg_color="#1a1a1a")  # Dark background
        
        # Create main container with gradient effect
        main_frame = ctk.CTkFrame(
            report_window,
            fg_color="#2c2c2c",  # Darker shade
            corner_radius=15,
            border_width=2,
            border_color="#00a8e8"  # Bright blue accent
        )
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Header with title
        header_frame = ctk.CTkFrame(main_frame, fg_color="transparent")
        header_frame.pack(fill="x", padx=20, pady=(20,10))
        
        header_label = ctk.CTkLabel(
            header_frame,
            text="Employee Performance Report",
            font=("Roboto", 24, "bold"),
            text_color="#ffffff"
        )
        header_label.pack(side="left")
        
        # Employee selection area with modern design
        selection_frame = ctk.CTkFrame(
            main_frame,
            fg_color="#363636",  # Slightly lighter shade
            corner_radius=10,
            border_width=1,
            border_color="#00a8e8"
        )
        selection_frame.pack(fill="x", padx=20, pady=10)
        
        select_label = ctk.CTkLabel(
            selection_frame,
            text="Select Employee:",
            font=("Roboto", 14),
            text_color="#ffffff"
        )
        select_label.pack(side="left", padx=15, pady=10)
        
        # Get employee list from database
        conn = sqlite3.connect('attendance.db')
        cursor = conn.cursor()
        cursor.execute("SELECT Employee_ID, First_Name, Last_Name FROM employees")
        employees = cursor.fetchall()
        
        employee_list = [f"{id} - {fname} {lname}" for id, fname, lname in employees]
        employee_var = tk.StringVar()
        
        # Custom styled combobox
        employee_dropdown = ctk.CTkOptionMenu(
            selection_frame,
            variable=employee_var,
            values=employee_list,
            width=300,
            font=("Roboto", 12),
            fg_color="#2c2c2c",
            button_color="#00a8e8",
            button_hover_color="#0086ba"
        )
        employee_dropdown.pack(side="left", padx=15, pady=10)
        
        # Generate report button with hover effect
        generate_button = ctk.CTkButton(
            selection_frame,
            text="Generate Report",
            command=lambda: generate_report(),
            font=("Roboto", 12, "bold"),
            fg_color="#00a8e8",
            hover_color="#0086ba",
            corner_radius=8,
            border_width=1,
            border_color="#00a8e8",
            height=35
        )
        generate_button.pack(side="right", padx=15, pady=10)
        
        # Report display area with scrollbar
        report_frame = ctk.CTkFrame(
            main_frame,
            fg_color="#363636",
            corner_radius=10,
            border_width=1,
            border_color="#00a8e8"
        )
        report_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        # Create text widget with custom styling
        report_text = ctk.CTkTextbox(
            report_frame,
            font=("Roboto", 12),
            fg_color="#2c2c2c",
            text_color="#ffffff",
            corner_radius=8,
            border_width=1,
            border_color="#404040"
        )
        report_text.pack(fill="both", expand=True, padx=10, pady=10)
        
        def generate_report():
            report_text.delete("1.0", "end")
            try:
                selected = employee_var.get()
                if not selected:
                    messagebox.showwarning("Warning", "Please select an employee")
                    return
                    
                employee_id = int(selected.split('-')[0].strip())
                
                # Get employee details
                cursor.execute("SELECT * FROM employees WHERE Employee_ID = ?", (employee_id,))
                employee = cursor.fetchone()
                
                # Get attendance records with proper time format
                cursor.execute("""
                    SELECT Date, 
                           time(Check_In) as Check_In, 
                           time(Check_Out) as Check_Out, 
                           CAST(Idle_Time_Minutes AS FLOAT) as Idle_Time_Minutes 
                    FROM attendance 
                    WHERE Employee_ID = ? 
                    ORDER BY Date DESC LIMIT 30
                """, (employee_id,))
                attendance = cursor.fetchall()
                
                # Get work activities
                cursor.execute("""
                    SELECT Date, 
                           Task_Name, 
                           time(Start_Time) as Start_Time, 
                           time(End_Time) as End_Time, 
                           Status 
                    FROM work_activity 
                    WHERE Employee_ID = ? 
                    ORDER BY Date DESC, Start_Time ASC
                """, (employee_id,))
                activities = cursor.fetchall()
                
                # Calculate metrics
                total_hours = 0
                total_idle = 0
                completed_tasks = 0
                in_progress_tasks = 0
                
                for record in attendance:
                    try:
                        check_in_str = str(record[1])
                        check_out_str = str(record[2])
                        
                        if ':' in check_in_str and ':' in check_out_str:
                            check_in = datetime.strptime(check_in_str, '%H:%M:%S')
                            check_out = datetime.strptime(check_out_str, '%H:%M:%S')
                            time_diff = check_out - check_in
                            hours = time_diff.total_seconds() / 3600
                            total_hours += hours
                        
                        idle_time = record[3]
                        if idle_time is not None:
                            total_idle += float(idle_time)
                            
                    except Exception as e:
                        print(f"Error processing attendance record: {e}")
                        continue
                
                for activity in activities:
                    if activity[4] == 'Completed':
                        completed_tasks += 1
                    else:
                        in_progress_tasks += 1
                
                # Insert formatted report with custom tags
                report_text.insert("end", "Employee Report\n", "header")
                report_text.insert("end", "="*50 + "\n\n")
                
                report_text.insert("end", f"Name: ", "highlight")
                report_text.insert("end", f"{employee[1]} {employee[2]}\n", "normal")
                report_text.insert("end", f"Department: ", "highlight")
                report_text.insert("end", f"{employee[4]}\n", "normal")
                report_text.insert("end", f"Contact: ", "highlight")
                report_text.insert("end", f"{employee[3]}\n\n", "normal")
                
                report_text.insert("end", "Attendance Summary\n", "subheader")
                report_text.insert("end", "-"*20 + "\n")
                report_text.insert("end", f"Total Working Hours: ", "highlight")
                report_text.insert("end", f"{total_hours:.2f}\n", "normal")
                
                if attendance:
                    report_text.insert("end", f"Average Daily Hours: ", "highlight")
                    report_text.insert("end", f"{total_hours/len(attendance):.2f}\n", "normal")
                    report_text.insert("end", f"Total Idle Time: ", "highlight")
                    report_text.insert("end", f"{total_idle:.0f} minutes\n", "normal")
                    report_text.insert("end", f"Average Daily Idle Time: ", "highlight")
                    report_text.insert("end", f"{total_idle/len(attendance):.1f} minutes\n\n", "normal")
                else:
                    report_text.insert("end", "No attendance records found\n\n", "normal")
                
                report_text.insert("end", "Work Activity Summary\n", "subheader")
                report_text.insert("end", "-"*20 + "\n")
                report_text.insert("end", f"Completed Tasks: ", "highlight")
                report_text.insert("end", f"{completed_tasks}\n", "normal")
                report_text.insert("end", f"In-Progress Tasks: ", "highlight")
                report_text.insert("end", f"{in_progress_tasks}\n", "normal")
                
                if completed_tasks + in_progress_tasks > 0:
                    task_completion_rate = (completed_tasks/(completed_tasks+in_progress_tasks))*100
                    report_text.insert("end", f"Task Completion Rate: ", "highlight")
                    report_text.insert("end", f"{task_completion_rate:.2f}%\n\n", "normal")
                else:
                    report_text.insert("end", "No tasks recorded\n\n", "normal")
                
                report_text.insert("end", "Recent Activities\n", "subheader")
                report_text.insert("end", "-"*20 + "\n")
                for activity in activities[:5]:
                    report_text.insert("end", f"• {activity[0]}: ", "highlight")
                    report_text.insert("end", f"{activity[1]} ({activity[4]})\n", "normal")
                    report_text.insert("end", f"  Duration: {activity[2]} to {activity[3]}\n", "normal")
                
                report_text.insert("end", "\nProductivity Analysis\n", "subheader")
                report_text.insert("end", "-"*20 + "\n")
                
                # Calculate and display productivity score
                productivity_score = 0
                if attendance:
                    avg_daily_hours = total_hours/len(attendance)
                    if avg_daily_hours >= 8:
                        productivity_score += 30
                    elif avg_daily_hours >= 7:
                        productivity_score += 20
                    
                    avg_idle_time = total_idle/len(attendance)
                    if avg_idle_time < 30:
                        productivity_score += 30
                    elif avg_idle_time < 45:
                        productivity_score += 20
                    
                    if completed_tasks + in_progress_tasks > 0:
                        task_completion_rate = (completed_tasks/(completed_tasks+in_progress_tasks))*100
                        if task_completion_rate >= 80:
                            productivity_score += 40
                        elif task_completion_rate >= 60:
                            productivity_score += 30
                
                report_text.insert("end", f"Overall Productivity Score: ", "highlight")
                report_text.insert("end", f"{productivity_score}/100\n\n", "normal")
                
                report_text.insert("end", "Recommendations\n", "subheader")
                report_text.insert("end", "-"*20 + "\n")
                if attendance:
                    if avg_daily_hours < 8:
                        report_text.insert("end", "• Consider improving time management to achieve standard working hours\n", "normal")
                    if avg_idle_time > 30:
                        report_text.insert("end", "• Work on reducing idle time during work hours\n", "normal")
                    if completed_tasks + in_progress_tasks > 0 and task_completion_rate < 80:
                        report_text.insert("end", "• Focus on completing existing tasks before taking new ones\n", "normal")
                
                # Department-specific recommendations
                report_text.insert("end", "\nDepartment-Specific Recommendations\n", "subheader")
                report_text.insert("end", "-"*20 + "\n")
                if employee[4] == "IT":
                    recommendations = [
                        "• Consider using project management tools for better task tracking",
                        "• Participate in code reviews to improve code quality",
                        "• Stay updated with latest technology trends",
                        "• Document code and technical decisions"
                    ]
                elif employee[4] == "HR":
                    recommendations = [
                        "• Schedule regular check-ins with team members",
                        "• Keep documentation up-to-date",
                        "• Organize team building activities",
                        "• Monitor employee satisfaction levels"
                    ]
                elif employee[4] == "Finance":
                    recommendations = [
                        "• Maintain regular financial reporting schedule",
                        "• Stay updated with latest financial regulations",
                        "• Review and optimize financial processes",
                        "• Monitor budget adherence"
                    ]
                elif employee[4] == "Marketing":
                    recommendations = [
                        "• Track campaign metrics regularly",
                        "• Stay active on social media platforms",
                        "• Analyze market trends and competition",
                        "• Create engaging content consistently"
                    ]
                
                for rec in recommendations:
                    report_text.insert("end", f"{rec}\n", "normal")
                
            except Exception as e:
                print(f"Error in generate_report: {str(e)}")
                traceback.print_exc()
                messagebox.showerror("Error", f"Error generating report: {str(e)}")
        
        # Handle window closing
        def on_closing():
            cursor.close()
            conn.close()
            report_window.destroy()
        
        report_window.protocol("WM_DELETE_WINDOW", on_closing)
        
        # Ensure window appears on top
        report_window.transient(self.root)
        report_window.grab_set()
        report_window.focus_set()

    def show_attendance_records(self):
        """Show attendance records in a new window"""
        try:
            # Create a new window for attendance records
            attendance_window = ctk.CTkToplevel(self.root)
            attendance_window.title("Attendance Records")
            attendance_window.geometry("1200x800")
            attendance_window.configure(fg_color="#1a1a1a")
            
            # Create main container
            main_frame = ctk.CTkFrame(
                attendance_window,
                fg_color="#2c2c2c",
                corner_radius=15,
                border_width=2,
                border_color="#00a8e8"
            )
            main_frame.pack(fill="both", expand=True, padx=20, pady=20)
            
            # Header
            header_frame = ctk.CTkFrame(main_frame, fg_color="transparent")
            header_frame.pack(fill="x", padx=20, pady=(20,10))
            
            header_label = ctk.CTkLabel(
                header_frame,
                text="Employee Attendance Records",
                font=("Roboto", 24, "bold"),
                text_color="#ffffff"
            )
            header_label.pack(side="left")
            
            # Create table frame
            table_frame = ctk.CTkFrame(
                main_frame,
                fg_color="#363636",
                corner_radius=10,
                border_width=1,
                border_color="#00a8e8"
            )
            table_frame.pack(fill="both", expand=True, padx=20, pady=10)
            
            # Create treeview with custom style
            style = ttk.Style()
            style.theme_use('default')
            
            # Configure treeview colors
            style.configure(
                "Custom.Treeview",
                background="#2c2c2c",
                foreground="#ffffff",
                fieldbackground="#2c2c2c",
                borderwidth=0,
                font=("Roboto", 10)
            )
            style.configure(
                "Custom.Treeview.Heading",
                background="#363636",
                foreground="#ffffff",
                borderwidth=1,
                font=("Roboto", 11, "bold")
            )
            
            # Create treeview
            tree = ttk.Treeview(
                table_frame,
                style="Custom.Treeview",
                columns=("Employee ID", "Name", "Date", "Check In", "Check Out", "Idle Time"),
                show="headings",
                height=25
            )
            
            # Define column headings and properties
            columns = {
                "Employee ID": 100,
                "Name": 200,
                "Date": 150,
                "Check In": 150,
                "Check Out": 150,
                "Idle Time": 150
            }
            
            for col, width in columns.items():
                tree.heading(col, text=col, anchor="w")
                tree.column(col, width=width, anchor="w")
            
            # Add scrollbars
            y_scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=tree.yview)
            x_scrollbar = ttk.Scrollbar(table_frame, orient="horizontal", command=tree.xview)
            tree.configure(yscrollcommand=y_scrollbar.set, xscrollcommand=x_scrollbar.set)
            
            # Pack scrollbars and tree
            y_scrollbar.pack(side="right", fill="y")
            x_scrollbar.pack(side="bottom", fill="x")
            tree.pack(fill="both", expand=True, padx=5, pady=5)
            
            # Get attendance records from database
            records = self.db.get_attendance_records()
            
            # Insert records into treeview with alternating colors
            for i, record in enumerate(records):
                employee_id = record[0]
                date = record[1]
                check_in = record[2]
                check_out = record[3] if record[3] else "Not marked"
                idle_time = record[4]
                name = f"{record[5]} {record[6]}"  # First_Name Last_Name
                
                # Alternate row colors
                tag = "even" if i % 2 == 0 else "odd"
                tree.insert("", "end", values=(employee_id, name, date, check_in, check_out, idle_time), tags=(tag,))
            
            # Configure row colors
            tree.tag_configure("odd", background="#2c2c2c")
            tree.tag_configure("even", background="#363636")
            
            # Add filter/search frame
            filter_frame = ctk.CTkFrame(
                main_frame,
                fg_color="#363636",
                corner_radius=10,
                border_width=1,
                border_color="#00a8e8"
            )
            filter_frame.pack(fill="x", padx=20, pady=10)
            
            # Add search entry
            search_var = tk.StringVar()
            search_entry = ctk.CTkEntry(
                filter_frame,
                placeholder_text="Search by name or ID...",
                width=200,
                font=("Roboto", 12),
                fg_color="#2c2c2c",
                border_color="#404040",
                text_color="#ffffff"
            )
            search_entry.pack(side="left", padx=10, pady=10)
            
            def filter_records(*args):
                search_term = search_entry.get().lower()
                for item in tree.get_children():
                    tree.delete(item)
                
                for i, record in enumerate(records):
                    employee_id = str(record[0])
                    name = f"{record[5]} {record[6]}".lower()
                    
                    if search_term in name or search_term in employee_id:
                        date = record[1]
                        check_in = record[2]
                        check_out = record[3] if record[3] else "Not marked"
                        idle_time = record[4]
                        display_name = f"{record[5]} {record[6]}"
                        
                        tag = "even" if i % 2 == 0 else "odd"
                        tree.insert("", "end", values=(employee_id, display_name, date, check_in, check_out, idle_time), tags=(tag,))
            
            # Bind search entry to filter function
            search_entry.bind("<KeyRelease>", filter_records)
            
            # Add export button
            export_button = ctk.CTkButton(
                filter_frame,
                text="Export to CSV",
                font=("Roboto", 12, "bold"),
                fg_color="#00a8e8",
                hover_color="#0086ba",
                corner_radius=8,
                border_width=1,
                border_color="#00a8e8",
                width=120,
                height=30
            )
            export_button.pack(side="right", padx=10, pady=10)
            
            # Ensure window appears on top
            attendance_window.transient(self.root)
            attendance_window.grab_set()
            attendance_window.focus_set()

        except Exception as e:
            print(f"Error showing attendance records: {str(e)}")
            traceback.print_exc()
            messagebox.showerror("Error", "Failed to load attendance records")

    def verify_face_encoding(self, image_path):
        """Verify that a face encoding can be generated and is valid"""
        try:
            # Load and verify the image
            image = face_recognition.load_image_file(image_path)
            if image is None:
                return False, "Failed to load image"
            
            # Convert to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            face_locations = face_recognition.face_locations(rgb_image, model="hog")
            if not face_locations:
                return False, "No face detected in image"
            
            # Generate encoding
            face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
            if not face_encodings:
                return False, "Failed to generate face encoding"
            
            # Verify encoding is valid
            encoding = face_encodings[0]
            if not np.any(encoding) or np.isnan(encoding).any():
                return False, "Invalid face encoding generated"
            
            return True, encoding
            
        except Exception as e:
            print(f"Error verifying face encoding: {str(e)}")
            traceback.print_exc()
            return False, f"Error: {str(e)}"

    def show_custom_report_generator(self):
        """Show a window to generate a custom report using data from CSV files"""
        # Create a new window for custom report generation
        custom_report_window = ctk.CTkToplevel(self.root)
        custom_report_window.title("Generate Custom Report")
        custom_report_window.geometry("800x900")
        custom_report_window.configure(fg_color="#1a1a1a")
        
        # Make the window modal and keep it on top
        custom_report_window.transient(self.root)
        custom_report_window.grab_set()
        custom_report_window.focus_set()
        
        # Create main container
        main_frame = ctk.CTkFrame(
            custom_report_window,
            fg_color="#2c2c2c",
            corner_radius=15,
            border_width=2,
            border_color="#00a8e8"
        )
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Create scrollable frame for form
        scroll_frame = ctk.CTkScrollableFrame(
            main_frame,
            fg_color="#363636",
            corner_radius=10,
            border_width=1,
            border_color="#00a8e8",
            width=700,
            height=700
        )
        scroll_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        # Employee Information Section
        info_label = ctk.CTkLabel(
            scroll_frame,
            text="Basic Employee Information",
            font=("Roboto", 18, "bold"),
            text_color="#ffffff"
        )
        info_label.pack(pady=(10, 20))
        
        # Employee ID
        id_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        id_frame.pack(fill="x", pady=5)
        
        id_label = ctk.CTkLabel(
            id_frame,
            text="Employee ID:",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        id_label.pack(side="left", padx=10)
        
        id_entry = ctk.CTkEntry(
            id_frame,
            font=("Roboto", 14),
            fg_color="#2c2c2c",
            border_color="#404040",
            text_color="#ffffff",
            width=300
        )
        id_entry.pack(side="left", padx=10)
        
        # Date Range
        date_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        date_frame.pack(fill="x", pady=5)
        
        start_date_label = ctk.CTkLabel(
            date_frame,
            text="Start Date (YYYY-MM-DD):",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        start_date_label.pack(side="left", padx=10)
        
        start_date_entry = ctk.CTkEntry(
            date_frame,
            font=("Roboto", 14),
            fg_color="#2c2c2c",
            border_color="#404040",
            text_color="#ffffff",
            width=300
        )
        start_date_entry.pack(side="left", padx=10)
        
        end_date_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        end_date_frame.pack(fill="x", pady=5)
        
        end_date_label = ctk.CTkLabel(
            end_date_frame,
            text="End Date (YYYY-MM-DD):",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        end_date_label.pack(side="left", padx=10)
        
        end_date_entry = ctk.CTkEntry(
            end_date_frame,
            font=("Roboto", 14),
            fg_color="#2c2c2c",
            border_color="#404040",
            text_color="#ffffff",
            width=300
        )
        end_date_entry.pack(side="left", padx=10)
        
        # Work Activity Section
        activity_label = ctk.CTkLabel(
            scroll_frame,
            text="Work Activity Data",
            font=("Roboto", 18, "bold"),
            text_color="#ffffff"
        )
        activity_label.pack(pady=(20, 10))
        
        # Task Name
        task_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        task_frame.pack(fill="x", pady=5)
        
        task_label = ctk.CTkLabel(
            task_frame,
            text="Task Name:",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        task_label.pack(side="left", padx=10)
        
        task_entry = ctk.CTkEntry(
            task_frame,
            font=("Roboto", 14),
            fg_color="#2c2c2c",
            border_color="#404040",
            text_color="#ffffff",
            width=300
        )
        task_entry.pack(side="left", padx=10)
        
        # Time Range
        time_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        time_frame.pack(fill="x", pady=5)
        
        start_time_label = ctk.CTkLabel(
            time_frame,
            text="Start Time (HH:MM):",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        start_time_label.pack(side="left", padx=10)
        
        start_time_entry = ctk.CTkEntry(
            time_frame,
            font=("Roboto", 14),
            fg_color="#2c2c2c",
            border_color="#404040",
            text_color="#ffffff",
            width=300
        )
        start_time_entry.pack(side="left", padx=10)
        
        end_time_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        end_time_frame.pack(fill="x", pady=5)
        
        end_time_label = ctk.CTkLabel(
            end_time_frame,
            text="End Time (HH:MM):",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        end_time_label.pack(side="left", padx=10)
        
        end_time_entry = ctk.CTkEntry(
            end_time_frame,
            font=("Roboto", 14),
            fg_color="#2c2c2c",
            border_color="#404040",
            text_color="#ffffff",
            width=300
        )
        end_time_entry.pack(side="left", padx=10)
        
        # Status
        status_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        status_frame.pack(fill="x", pady=5)
        
        status_label = ctk.CTkLabel(
            status_frame,
            text="Status:",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        status_label.pack(side="left", padx=10)
        
        status_var = tk.StringVar(value="In Progress")
        status_radio1 = ctk.CTkRadioButton(
            status_frame,
            text="In Progress",
            variable=status_var,
            value="In Progress",
            font=("Roboto", 14),
            text_color="#ffffff"
        )
        status_radio1.pack(side="left", padx=10)
        
        status_radio2 = ctk.CTkRadioButton(
            status_frame,
            text="Completed",
            variable=status_var,
            value="Completed",
            font=("Roboto", 14),
            text_color="#ffffff"
        )
        status_radio2.pack(side="left", padx=10)
        
        # Work Report
        report_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        report_frame.pack(fill="x", pady=5)
        
        report_label = ctk.CTkLabel(
            report_frame,
            text="Work Report:",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        report_label.pack(side="left", padx=10)
        
        report_text = ctk.CTkTextbox(
            report_frame,
            font=("Roboto", 14),
            fg_color="#2c2c2c",
            border_color="#404040",
            text_color="#ffffff",
            width=300,
            height=100
        )
        report_text.pack(side="left", padx=10)
        
        # Productivity Score
        score_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        score_frame.pack(fill="x", pady=5)
        
        score_label = ctk.CTkLabel(
            score_frame,
            text="Productivity Score (1-10):",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        score_label.pack(side="left", padx=10)
        
        score_entry = ctk.CTkEntry(
            score_frame,
            font=("Roboto", 14),
            fg_color="#2c2c2c",
            border_color="#404040",
            text_color="#ffffff",
            width=300
        )
        score_entry.pack(side="left", padx=10)
        
        def generate_report():
            try:
                # Get all input values
                employee_id = id_entry.get().strip()
                start_date = start_date_entry.get().strip()
                end_date = end_date_entry.get().strip()
                task_name = task_entry.get().strip()
                start_time = start_time_entry.get().strip()
                end_time = end_time_entry.get().strip()
                status = status_var.get()
                report = report_text.get("1.0", "end-1c").strip()
                score = score_entry.get().strip()
                
                # Validate inputs
                if not all([employee_id, start_date, end_date, task_name, start_time, end_time, report]):
                    messagebox.showerror("Error", "Please fill in all required fields")
                    return
                
                # Calculate productivity score if not provided
                if not score:
                    # Get NLP analysis results
                    tasks = extract_tasks(report)
                    sentiment = detect_sentiment(report)
                    nlp_score = get_productivity_score(sentiment, len(tasks))
                    score = str(nlp_score / 10)  # Convert to 1-10 scale
                else:
                    try:
                        score = float(score)
                        if not (1 <= score <= 10):
                            messagebox.showerror("Error", "Productivity score must be between 1 and 10")
                            return
                    except ValueError:
                        messagebox.showerror("Error", "Productivity score must be a number between 1 and 10")
                        return
                
                # Add work activity to database
                result = self.db.add_work_activity(
                    employee_id=int(employee_id),
                    date=start_date,
                    task_name=task_name,
                    start_time=start_time,
                    end_time=end_time,
                    status=status,
                    report_text=report,
                    productivity_score=float(score) * 10  # Convert back to 0-100 scale
                )
                
                if result:
                    # Generate and show report
                    self.show_reports()
                    custom_report_window.destroy()
                else:
                    messagebox.showerror("Error", "Failed to add work activity")
                    
            except Exception as e:
                messagebox.showerror("Error", f"An error occurred: {str(e)}")
        
        # Generate Report Button
        generate_button = ctk.CTkButton(
            scroll_frame,
            text="Generate Report",
            font=("Roboto", 16, "bold"),
            fg_color="#00a8e8",
            hover_color="#0077cc",
            command=generate_report
        )
        generate_button.pack(pady=20)
        
        # Add close button for the main window
        close_button = ctk.CTkButton(
            main_frame,
            text="Close",
            command=custom_report_window.destroy,
            font=("Roboto", 14, "bold"),
            fg_color="#00a8e8",
            hover_color="#0086ba",
            width=200,
            height=40
        )
        close_button.pack(pady=10)

    def run(self):
        """Start the application"""
        self.root.mainloop()
        # Cleanup on exit
        self.stop_recognition()

    def show_work_activity_form(self):
        """Show form for adding work activity with NLP analysis"""
        # Create new window
        form_window = ctk.CTkToplevel(self.root)
        form_window.title("Add Work Activity")
        form_window.geometry("1000x800")
        form_window.configure(fg_color="#1a1a1a")  # Dark background
        
        # Create main container with gradient effect
        main_frame = ctk.CTkFrame(
            form_window,
            fg_color="#2c2c2c",  # Darker shade
            corner_radius=15,
            border_width=2,
            border_color="#00a8e8"  # Bright blue accent
        )
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Header with title
        header_frame = ctk.CTkFrame(main_frame, fg_color="transparent")
        header_frame.pack(fill="x", padx=20, pady=(20,10))
        
        header_label = ctk.CTkLabel(
            header_frame,
            text="Add Work Activity",
            font=("Roboto", 24, "bold"),
            text_color="#ffffff"
        )
        header_label.pack(side="left")
        
        # Create scrollable frame for form
        scroll_frame = ctk.CTkScrollableFrame(
            main_frame,
            fg_color="#363636",  # Slightly lighter shade
            corner_radius=10,
            border_width=1,
            border_color="#00a8e8",
            width=900,
            height=600
        )
        scroll_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        # Employee Selection
        employee_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        employee_frame.pack(fill="x", pady=10)
        
        employee_label = ctk.CTkLabel(
            employee_frame,
            text="Select Employee:",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        employee_label.pack(side="left", padx=10)
        
        # Get employee list
        employees = self.db.get_employee_list()
        employee_list = [f"{emp[0]} - {emp[1]} {emp[2]}" for emp in employees]
        employee_var = tk.StringVar()
        
        employee_dropdown = ctk.CTkOptionMenu(
            employee_frame,
            variable=employee_var,
            values=employee_list,
            font=("Roboto", 14),
            fg_color="#2c2c2c",
            button_color="#00a8e8",
            button_hover_color="#0086ba",
            width=300
        )
        employee_dropdown.pack(side="left", padx=10)
        
        # Task Name
        task_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        task_frame.pack(fill="x", pady=10)
        
        task_label = ctk.CTkLabel(
            task_frame,
            text="Task Name:",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        task_label.pack(side="left", padx=10)
        
        task_entry = ctk.CTkEntry(
            task_frame,
            font=("Roboto", 14),
            fg_color="#2c2c2c",
            border_color="#404040",
            text_color="#ffffff",
            width=300
        )
        task_entry.pack(side="left", padx=10)
        
        # Time Range
        time_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        time_frame.pack(fill="x", pady=10)
        
        start_time_label = ctk.CTkLabel(
            time_frame,
            text="Start Time (HH:MM):",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        start_time_label.pack(side="left", padx=10)
        
        start_time_entry = ctk.CTkEntry(
            time_frame,
            font=("Roboto", 14),
            fg_color="#2c2c2c",
            border_color="#404040",
            text_color="#ffffff",
            width=150
        )
        start_time_entry.pack(side="left", padx=10)
        
        end_time_label = ctk.CTkLabel(
            time_frame,
            text="End Time (HH:MM):",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        end_time_label.pack(side="left", padx=10)
        
        end_time_entry = ctk.CTkEntry(
            time_frame,
            font=("Roboto", 14),
            fg_color="#2c2c2c",
            border_color="#404040",
            text_color="#ffffff",
            width=150
        )
        end_time_entry.pack(side="left", padx=10)
        
        # Status
        status_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        status_frame.pack(fill="x", pady=10)
        
        status_label = ctk.CTkLabel(
            status_frame,
            text="Status:",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        status_label.pack(side="left", padx=10)
        
        status_var = tk.StringVar(value="In Progress")
        status_radio1 = ctk.CTkRadioButton(
            status_frame,
            text="In Progress",
            variable=status_var,
            value="In Progress",
            font=("Roboto", 14),
            text_color="#ffffff"
        )
        status_radio1.pack(side="left", padx=10)
        
        status_radio2 = ctk.CTkRadioButton(
            status_frame,
            text="Completed",
            variable=status_var,
            value="Completed",
            font=("Roboto", 14),
            text_color="#ffffff"
        )
        status_radio2.pack(side="left", padx=10)
        
        # Work Report
        report_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        report_frame.pack(fill="x", pady=10)
        
        report_label = ctk.CTkLabel(
            report_frame,
            text="Work Report:",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        report_label.pack(side="left", padx=10)
        
        report_text = ctk.CTkTextbox(
            report_frame,
            font=("Roboto", 14),
            fg_color="#2c2c2c",
            border_color="#404040",
            text_color="#ffffff",
            width=700,
            height=200
        )
        report_text.pack(side="left", padx=10)
        
        # Productivity Score
        score_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        score_frame.pack(fill="x", pady=10)
        
        score_label = ctk.CTkLabel(
            score_frame,
            text="Productivity Score (0-100):",
            font=("Roboto", 14),
            text_color="#ffffff",
            width=150
        )
        score_label.pack(side="left", padx=10)
        
        score_entry = ctk.CTkEntry(
            score_frame,
            font=("Roboto", 14),
            fg_color="#2c2c2c",
            border_color="#404040",
            text_color="#ffffff",
            width=150
        )
        score_entry.pack(side="left", padx=10)
        
        # Analysis section
        analysis_frame = ctk.CTkFrame(scroll_frame, fg_color="#2c2c2c")
        analysis_frame.pack(fill="x", pady=10)
        
        analysis_label = ctk.CTkLabel(
            analysis_frame,
            text="NLP Analysis Results",
            font=("Roboto", 16, "bold"),
            text_color="#ffffff"
        )
        analysis_label.pack(pady=10)
        
        analysis_text = ctk.CTkTextbox(
            analysis_frame,
            font=("Roboto", 14),
            fg_color="#363636",
            border_color="#404040",
            text_color="#ffffff",
            width=700,
            height=150
        )
        analysis_text.pack(fill="both", expand=True, padx=20, pady=10)
        
        def analyze_report():
            """Analyze the report text using NLP"""
            text = report_text.get("1.0", "end-1c")
            if not text.strip():
                messagebox.showerror("Error", "Please enter a work report")
                return
                
            try:
                # Import NLP module functions
                from nlp_module import extract_tasks, summarize_report, detect_sentiment, get_productivity_score
                
                # Get NLP analysis results
                tasks = extract_tasks(text)
                summary = summarize_report(text)
                sentiment = detect_sentiment(text)
                nlp_score = get_productivity_score(sentiment, len(tasks))
                
                # Update analysis text
                analysis_text.delete("1.0", "end")
                analysis_text.insert("1.0", f"Detected Tasks:\n{', '.join(tasks)}\n\n")
                analysis_text.insert("end", f"Summary:\n{summary}\n\n")
                analysis_text.insert("end", f"Sentiment: {sentiment:.2f}\n")
                analysis_text.insert("end", f"NLP Score: {nlp_score:.2f}")
                
                # Update productivity score
                score_entry.delete(0, "end")
                score_entry.insert(0, f"{nlp_score:.0f}")
                
            except Exception as e:
                messagebox.showerror("Error", f"Error analyzing report: {str(e)}")
        
        def save_activity():
            """Save the work activity"""
            try:
                # Get selected employee ID
                selected = employee_var.get()
                if not selected:
                    messagebox.showerror("Error", "Please select an employee")
                    return
                    
                employee_id = int(selected.split('-')[0].strip())
                
                # Validate inputs
                if not task_entry.get().strip():
                    messagebox.showerror("Error", "Please enter a task name")
                    return
                    
                if not start_time_entry.get().strip() or not end_time_entry.get().strip():
                    messagebox.showerror("Error", "Please enter start and end times")
                    return
                    
                if not report_text.get("1.0", "end-1c").strip():
                    messagebox.showerror("Error", "Please enter a work report")
                    return
                    
                try:
                    score = float(score_entry.get())
                    if not 0 <= score <= 100:
                        raise ValueError()
                except ValueError:
                    messagebox.showerror("Error", "Productivity score must be between 0 and 100")
                    return
                
                # Save to database
                self.db.add_work_activity(
                    employee_id,
                    datetime.now().strftime("%Y-%m-%d"),
                    task_entry.get().strip(),
                    start_time_entry.get().strip(),
                    end_time_entry.get().strip(),
                    status_var.get(),
                    report_text.get("1.0", "end-1c").strip(),
                    score
                )
                
                messagebox.showinfo("Success", "Work activity saved successfully")
                form_window.destroy()
                
            except Exception as e:
                messagebox.showerror("Error", f"Error saving work activity: {str(e)}")
        
        # Buttons
        button_frame = ctk.CTkFrame(main_frame, fg_color="transparent")
        button_frame.pack(fill="x", pady=20)
        
        ctk.CTkButton(
            button_frame,
            text="Analyze Report",
            command=analyze_report,
            font=("Roboto", 14, "bold"),
            fg_color="#4CAF50",
            hover_color="#45a049",
            width=150,
            height=40
        ).pack(side="left", padx=10)
        
        ctk.CTkButton(
            button_frame,
            text="Save Activity",
            command=save_activity,
            font=("Roboto", 14, "bold"),
            fg_color="#2196F3",
            hover_color="#1976D2",
            width=150,
            height=40
        ).pack(side="right", padx=10)
        
        # Make window modal and keep it on top
        form_window.transient(self.root)
        form_window.grab_set()
        form_window.focus_set()

    def show_employee_selection_dialog(self):
        """Show a dialog to select an employee"""
        # Create a new window
        dialog = ctk.CTkToplevel(self.root)
        dialog.title("Select Employee")
        dialog.geometry("400x500")
        dialog.configure(fg_color="#f0f0f0")
        
        # Main frame
        main_frame = ctk.CTkFrame(dialog, fg_color="#ffffff")
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Header
        header = ctk.CTkLabel(
            main_frame,
            text="Select Employee",
            font=("Helvetica", 20, "bold"),
            text_color="#333333"
        )
        header.pack(pady=20)
        
        # Get employee list
        employees = self.db.get_employee_list()
        
        # Create a listbox
        listbox = tk.Listbox(
            main_frame,
            font=("Helvetica", 12),
            selectmode=tk.SINGLE,
            width=40,
            height=15
        )
        listbox.pack(pady=10, padx=20)
        
        # Add employees to listbox
        for emp in employees:
            listbox.insert(tk.END, f"{emp[0]} - {emp[1]} {emp[2]} ({emp[3]})")
        
        # Selected employee ID
        selected_id = [None]
        
        def on_select():
            selection = listbox.curselection()
            if selection:
                # Extract employee ID from the selected item
                emp_str = listbox.get(selection[0])
                selected_id[0] = int(emp_str.split(" - ")[0])
                dialog.destroy()
        
        # Select button
        select_button = ctk.CTkButton(
            main_frame,
            text="Select",
            command=on_select,
            width=150,
            height=35,
            font=("Helvetica", 12)
        )
        select_button.pack(pady=20)
        
        # Make dialog modal
        dialog.transient(self.root)
        dialog.grab_set()
        self.root.wait_window(dialog)
        
        return selected_id[0]

    def generate_report(self, employee_id, start_date, end_date):
        try:
            # Get employee details
            employee = self.db.get_employee_details(employee_id)
            if not employee:
                return "Employee not found."
                
            # Get attendance records
            attendance_records = self.db.get_attendance_records(employee_id, start_date, end_date)
            
            # Calculate metrics
            total_days = len(attendance_records)
            total_hours = sum(
                (datetime.strptime(record[3], "%H:%M") - datetime.strptime(record[2], "%H:%M")).total_seconds() / 3600
                for record in attendance_records
                if record[2] and record[3]
            )
            avg_daily_hours = total_hours / total_days if total_days > 0 else 0
            
            total_idle_time = sum(record[4] or 0 for record in attendance_records)
            avg_idle_time = total_idle_time / total_days if total_days > 0 else 0
            
            # Get work activities
            activities = []
            current_date = datetime.strptime(start_date, "%Y-%m-%d")
            end = datetime.strptime(end_date, "%Y-%m-%d")
            
            while current_date <= end:
                date_str = current_date.strftime("%Y-%m-%d")
                day_activities = self.db.get_work_activities(employee_id, date_str)
                activities.extend(day_activities)
                current_date += timedelta(days=1)
            
            # Calculate task metrics
            total_tasks = len(activities)
            completed_tasks = sum(1 for activity in activities if activity[3] == "Completed")
            completion_rate = (completed_tasks / total_tasks * 100) if total_tasks > 0 else 0
            
            # Calculate productivity score
            productivity_score = sum(activity[5] or 0 for activity in activities) / total_tasks if total_tasks > 0 else 0
            
            # Generate report
            report = f"""
Employee Performance Report
=========================

Employee Information:
-------------------
ID: {employee[0]}
Name: {employee[1]} {employee[2]}
Department: {employee[4]}

Attendance Summary:
-----------------
Period: {start_date} to {end_date}
Total Days: {total_days}
Average Daily Hours: {avg_daily_hours:.2f}
Average Idle Time: {avg_idle_time:.2f} minutes

Task Performance:
---------------
Total Tasks: {total_tasks}
Completed Tasks: {completed_tasks}
Completion Rate: {completion_rate:.1f}%
Productivity Score: {productivity_score:.1f}

Recommendations:
--------------
"""
            
            # Add recommendations based on metrics
            if avg_daily_hours < 6:
                report += "- Consider increasing daily work hours to improve productivity\n"
            if avg_idle_time > 60:
                report += "- High idle time detected. Focus on reducing distractions\n"
            if completion_rate < 70:
                report += "- Task completion rate is below target. Consider breaking down tasks\n"
            if productivity_score < 70:
                report += "- Overall productivity needs improvement. Review work patterns\n"
                
            return report
            
        except Exception as e:
            print(f"Error generating report: {e}")
            return "Error generating report."

    def submit_work_activity(self, task_name, start_time, end_time, status, report_text, productivity_score):
        """Submit a work activity to the database"""
        try:
            # Get current employee ID
            if not hasattr(self, 'current_employee_id') or not self.current_employee_id:
                # If no current employee, show employee selection dialog
                employee_id = self.show_employee_selection_dialog()
                if not employee_id:
                    return False, "No employee selected"
            else:
                employee_id = self.current_employee_id
            
            # Save to database
            success = self.db.add_work_activity(
                employee_id,
                datetime.now().strftime("%Y-%m-%d"),
                task_name,
                start_time,
                end_time,
                status,
                report_text,
                productivity_score
            )
            
            if success:
                return True, "Work activity saved successfully!"
            else:
                return False, "Failed to save work activity"
        except Exception as e:
            print(f"Error details: {e}")
            return False, f"Error saving work activity: {str(e)}"

    def show_employee_selection_dialog(self):
        """Show a dialog to select an employee"""
        # Create a new window
        dialog = ctk.CTkToplevel(self.root)
        dialog.title("Select Employee")
        dialog.geometry("400x500")
        dialog.configure(fg_color="#f0f0f0")
        
        # Main frame
        main_frame = ctk.CTkFrame(dialog, fg_color="#ffffff")
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Header
        header = ctk.CTkLabel(
            main_frame,
            text="Select Employee",
            font=("Helvetica", 20, "bold"),
            text_color="#333333"
        )
        header.pack(pady=20)
        
        # Get employee list
        employees = self.db.get_employee_list()
        
        # Create a listbox
        listbox = tk.Listbox(
            main_frame,
            font=("Helvetica", 12),
            selectmode=tk.SINGLE,
            width=40,
            height=15
        )
        listbox.pack(pady=10, padx=20)
        
        # Add employees to listbox
        for emp in employees:
            listbox.insert(tk.END, f"{emp[0]} - {emp[1]} {emp[2]} ({emp[3]})")
        
        # Selected employee ID
        selected_id = [None]
        
        def on_select():
            selection = listbox.curselection()
            if selection:
                # Extract employee ID from the selected item
                emp_str = listbox.get(selection[0])
                selected_id[0] = int(emp_str.split(" - ")[0])
                dialog.destroy()
        
        # Select button
        select_button = ctk.CTkButton(
            main_frame,
            text="Select",
            command=on_select,
            width=150,
            height=35,
            font=("Helvetica", 12)
        )
        select_button.pack(pady=20)
        
        # Make dialog modal
        dialog.transient(self.root)
        dialog.grab_set()
        self.root.wait_window(dialog)
        
        return selected_id[0]

if __name__ == "__main__":
    app = AttendanceSystem()
    app.run()