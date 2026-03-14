# Face Recognition & Work Hour Logging System

This application uses face recognition to log employee entry and exit times, storing the data in MongoDB.

## Features
- Live face detection and recognition
- Voice announcements for recognized faces
- MongoDB integration for attendance logging
- Unknown face detection with registration suggestion

## Setup Instructions

1. Install Python 3.8 or higher
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the root directory with your MongoDB connection string:
   ```
   MONGODB_URI=your_mongodb_connection_string
   ```
4. Create a `known_faces` directory and add employee photos with their names as filenames (e.g., `john_doe.jpg`)

## Usage
Run the application:
```bash
python main.py
```

## Directory Structure
- `main.py`: Main application file
- `face_recognition_system.py`: Face recognition logic
- `database.py`: MongoDB operations
- `known_faces/`: Directory for storing known face images
- `.env`: Environment variables (create this file) 