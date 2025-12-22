import cv2
import mediapipe as mp
import pandas as pd
import os
import glob

# --- Configuration ---
IMAGE_DIR = 'dataset/data/6'        # Path to your dataset folder
OUTPUT_FILE = 'hand_landmarks6.csv'
ALLOWED_EXTENSIONS = ['*.jpg', '*.jpeg', '*.png']

# --- Initialize MediaPipe Hands ---
mp_hands = mp.solutions.hands
# static_image_mode=True is vital for processing independent images
hands = mp_hands.Hands(
    static_image_mode=True,      
    max_num_hands=9,             # Change to 1 if you only want the primary hand
    min_detection_confidence=0.5
)

data = []

# --- Helper Function to Get Image Paths ---
image_files = []
for ext in ALLOWED_EXTENSIONS:
    image_files.extend(glob.glob(os.path.join(IMAGE_DIR, ext)))

print(f"Found {len(image_files)} images. Starting processing...")

# --- Main Processing Loop ---
for idx, img_path in enumerate(image_files):
    
    # Read image
    image = cv2.imread(img_path)
    if image is None:
        print(f"Skipping corrupt image: {img_path}")
        continue

    # Convert BGR (OpenCV default) to RGB (MediaPipe requirement)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Process image
    results = hands.process(image_rgb)

    # If hands are detected
    if results.multi_hand_landmarks:
        for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            
            # Get handedness (Left/Right)
            # Note: MediaPipe assumes mirror image for selfie cameras, so 'Left' might appear 'Right'
            handedness = results.multi_handedness[hand_idx].classification[0].label
            
            # Create a dictionary for the current row
            row = {
                'image_name': os.path.basename(img_path),
                'hand_id': hand_idx,
                'handedness': handedness
            }
            
            # Extract all 21 landmarks (x, y, z)
            for i, landmark in enumerate(hand_landmarks.landmark):
                # Normalized coordinates (0.0 to 1.0) relative to image width/height
                row[f'landmark_{i}_x'] = landmark.x
                row[f'landmark_{i}_y'] = landmark.y
                row[f'landmark_{i}_z'] = landmark.z
                # Note: 'z' is relative depth from the wrist, not absolute depth
            
            data.append(row)

    if (idx + 1) % 10 == 0:
        print(f"Processed {idx + 1}/{len(image_files)} images...")

# --- Save Data to CSV ---
df = pd.DataFrame(data)
df.to_csv(OUTPUT_FILE, index=False)
hands.close()

print(f"Done! Extracted {len(df)} hands from {len(image_files)} images.")
print(f"Saved to {OUTPUT_FILE}")