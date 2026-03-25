from flask import Flask, Response
from picamera2 import Picamera2
import cv2
import numpy as np
import time
from time import sleep
from picrawler import Picrawler
import threading

app = Flask(__name__)

crawler = Picrawler()
movement_thread_alive = True
speed = 80
desired_action = "None"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MIN_AREA = 800
LEFT_BOUNDARY = 213
RIGHT_BOUNDARY = 426


current_time = 0
previous_time = 0
fps = 0

# ----------------------------
# Camera setup
# ----------------------------
picam2 = Picamera2()
config = picam2.create_video_configuration(
    main={"size": (FRAME_WIDTH, FRAME_HEIGHT), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()
time.sleep(1)

#----------------------
# Movement Logic
#----------------------
def move():
    while movement_thread_alive:
        if desired_action == "Turn Left":
            crawler.do_action('turn left', 1, speed)   # Turn left
            sleep(1)
        elif desired_action == "Turn Right":
            crawler.do_action('turn right', 1, speed)   # Turn Right
            sleep(1)
        else:
            sleep(0.1)

#----------------------
# For calculating FPS
#----------------------
def calc_fps():
    global current_time
    global previous_time
    global fps
    current_time = time.time()
    if previous_time != 0:
        fps = 1/(current_time - previous_time)
        previous_time = current_time
        return fps
    else:
        previous_time = current_time
        fps = 0
        return fps


#----------------------------------------
# Main logic script for video processing
#----------------------------------------
def generate_frames():
    global desired_action
    while True:
        frame = picam2.capture_array()

        #Picamera2 gives RGB, OpenCV expects BGR for many operations
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        #Only want blue in hue angle range
        lower_blue = np.array([90, 120, 70])
        upper_blue = np.array([130, 255, 255])

        mask = cv2.inRange(hsv, lower_blue, upper_blue)

        #noise removal
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        found = False
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)

            if area > MIN_AREA:
                x, y, w, h = cv2.boundingRect(largest)
                cx = x + w // 2
                cy = y + h // 2

                if cx < LEFT_BOUNDARY:
                    desired_action = "Turn Left"
                elif cx > RIGHT_BOUNDARY:
                    desired_action = "Turn Right"
                else:
                    desired_action = "None"

                frame_time = calc_fps()
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                cv2.putText(frame, f"RED x={cx} y={cy}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame, f"FPS={int(frame_time)}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                found = True

        if not found:
            desired_action = "None"
            frame_time = calc_fps()
            cv2.putText(frame, "No red object detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"FPS={int(frame_time)}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        #Convert Back to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    

@app.route('/')
def index():
    return """
    <html>
      <head><title>PiCrawler Red Tracker</title></head>
      <body>
        <h1>PiCrawler Red Tracker</h1>
        <img src="/video_feed" width="640" height="480">
      </body>
    </html>
    """

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    
    try:
        crawler.do_step('stand', 40)  # Stand up
        sleep(1)
        movement_thread = threading.Thread(target=move, daemon=True)
        movement_thread.start()
        app.run(host='0.0.0.0', port=5000, debug=False)

    except KeyboardInterrupt:
        print("\nCtrl+C pressed...")

    finally:
        movement_thread_alive = False
        crawler.do_step('sit', 40)  # Sit down before exit
        sleep(1.0)