import os
import cv2
import numpy as np

os.makedirs("sample_images", exist_ok=True)


def create_vehicle_plate_image(filename, plate_text, bg_color, text_color, car_color):
    # Create a road + car rear bumper scene (800x500)
    img = np.full((500, 800, 3), (60, 60, 65), dtype=np.uint8)

    # Draw car body & rear bumper
    cv2.rectangle(img, (100, 80), (700, 420), car_color, -1)
    cv2.rectangle(img, (100, 80), (700, 420), (30, 30, 30), 4)

    # Draw tail lights
    cv2.rectangle(img, (125, 130), (210, 190), (0, 0, 200), -1)
    cv2.rectangle(img, (590, 130), (675, 190), (0, 0, 200), -1)

    # Draw license plate rectangle (aspect ratio ~ 4.2:1 for OpenCV detector)
    px1, py1, px2, py2 = 220, 240, 580, 325
    cv2.rectangle(img, (px1, py1), (px2, py2), bg_color, -1)
    cv2.rectangle(img, (px1, py1), (px2, py2), (20, 20, 20), 4)

    # Blue IND strip on the left (standard Indian HSRP look)
    cv2.rectangle(img, (px1 + 4, py1 + 4), (px1 + 38, py2 - 4), (180, 70, 20), -1)
    cv2.putText(img, "IND", (px1 + 7, py1 + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # Draw registration number
    cv2.putText(
        img,
        plate_text,
        (px1 + 48, py1 + 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        text_color,
        3,
        cv2.LINE_AA,
    )

    output_path = os.path.join("sample_images", filename)
    cv2.imwrite(output_path, img)
    print(f"Created: {output_path}")


# 1. Private Vehicle (White plate, black text)
create_vehicle_plate_image("car_private_wb.jpg", "WB24AB1234", (245, 245, 245), (15, 15, 15), (120, 120, 130))

# 2. Commercial Vehicle (Yellow plate, black text)
create_vehicle_plate_image("car_commercial_dl.jpg", "DL01CA4589", (0, 215, 255), (15, 15, 15), (90, 100, 110))

# 3. Electric Vehicle (Green plate, white text)
create_vehicle_plate_image("car_ev_mh.jpg", "MH12EV7890", (40, 140, 40), (250, 250, 250), (160, 160, 165))