from flask import Flask, render_template, Response
import cv2
import face_recognition
import numpy as np
import openpyxl
from datetime import datetime
from threading import Thread

app = Flask(__name__)

# Initialize Excel workbook for attendance
wb = openpyxl.Workbook()
sheet = wb.active
sheet.title = "Attendance"
sheet.append(["Name", "Time"])

# Known face encodings and names
known_face_encodings = []
known_face_names = [ "YASIR","VIVEK","SHAIVY"]

# Load known face images and encode them
known_face_encodings.extend([
    
    face_recognition.face_encodings(face_recognition.load_image_file(r"C:\Users\hp\Downloads\WhatsApp Image 2025-01-01 at 2.55.32 AM.jpeg"))[0],
    face_recognition.face_encodings(face_recognition.load_image_file(r"C:\Users\hp\Downloads\WhatsApp Image 2025-01-01 at 2.53.34 AM.jpeg"))[0],
    face_recognition.face_encodings(face_recognition.load_image_file(r"C:\Users\hp\Downloads\WhatsApp Image 2025-01-01 at 2.57.30 AM.jpeg"))[0]
    
])

attendance_marked = []
face_detection_times = {}

# Video capture
video_capture = cv2.VideoCapture(0)

def mark_attendance(name):
    """Marks attendance in memory and saves it to Excel."""
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    attendance_marked.append((name, current_time))
    sheet.append([name, current_time])
    wb.save("attendance.xlsx")

def process_frame(frame):
    """Process the frame to detect faces and recognize them."""
    # Resize frame for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

    # Face detection and recognition
    face_locations = face_recognition.face_locations(small_frame)
    face_encodings = face_recognition.face_encodings(small_frame, face_locations)
    current_time = datetime.now()

    # Process each detected face
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"

        if True in matches:
            best_match_index = matches.index(True)
            name = known_face_names[best_match_index]

            if not any(entry[0] == name for entry in attendance_marked):
                if name not in face_detection_times:
                    face_detection_times[name] = current_time
                else:
                    detection_duration = (current_time - face_detection_times[name]).total_seconds()
                    if detection_duration >= 3:
                        mark_attendance(name)
                        del face_detection_times[name]
            else:
                face_detection_times.pop(name, None)
        else:
            face_detection_times.pop(name, None)

        # Scale back to original frame size and draw bounding box
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_COMPLEX, 0.9, (0, 0, 255), 2)

    return frame

def generate_frames():
    """Capture frames from webcam and send them as a stream."""
    while True:
        success, frame = video_capture.read()
        if not success:
            break

        frame = process_frame(frame)

        # Encode frame to JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    """Pass attendance list and datetime module to the template."""
    return render_template('index.html', attendance=attendance_marked, datetime=datetime)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/shutdown')
def shutdown():
    """Shutdown route for safely closing the app."""
    global video_capture
    video_capture.release()
    return "Video capture released and app shutdown!"

if __name__ == '__main__':
    # Start the Flask app in a separate thread for better responsiveness
    thread = Thread(target=app.run, kwargs={'debug': True, 'use_reloader': False})
    thread.start()