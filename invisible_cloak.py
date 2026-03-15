import cv2
import numpy as np
import time

# Start webcam
cap = cv2.VideoCapture(0)
time.sleep(2)

# Capture background
print("Capturing background. Please move out of frame...")
for i in range(60):
    ret, background = cap.read()

background = np.flip(background, axis=1)  # Flip to match mirror view

print("Background captured. You can now enter the frame with the cloak!")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = np.flip(frame, axis=1)

    # Convert BGR to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Define the cloak color range (here it's red — adjust if you're using a different color)
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)

    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    # Combine masks for red color
    red_mask = mask1 + mask2

    # Refine mask
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_DILATE, np.ones((3, 3), np.uint8))

    # Invert mask to keep parts without cloak
    inverse_mask = cv2.bitwise_not(red_mask)

    # Segment out non-cloak parts from the frame
    visible_part = cv2.bitwise_and(frame, frame, mask=inverse_mask)

    # Segment cloak part from the background
    cloak_part = cv2.bitwise_and(background, background, mask=red_mask)

    # Combine both
    final_output = cv2.addWeighted(visible_part, 1, cloak_part, 1, 0)

    cv2.imshow("Invisibility Cloak", final_output)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
