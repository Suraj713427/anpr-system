# Project 6: Automated Number Plate Recognition (ANPR) System

## Objective
An Automated Number Plate Recognition (ANPR) system that detects vehicle number plates from traffic images, enhances and segments the plate region, and applies Optical Character Recognition (OCR) to extract registration numbers for automated toll and parking management.

## Key Features
- **Dual-Mode Plate Detection:** Supports custom-trained **YOLOv8** (`.pt`) weights with a built-in **OpenCV** Canny-edge and rectangular contour fallback detector.
- **Image Enhancement & Segmentation:** Applies border trimming, bicubic upscaling, unsharp-mask sharpening, **CLAHE** contrast enhancement, and **Otsu thresholding** with morphological cleanup.
- **Indian HSRP OCR Normalization:** Uses **EasyOCR** with alphanumeric filtering and position-aware character correction for Indian registration formats (e.g., `WB24AB1234`, `GJ08DG9292`).
- **ANPR Vision Command Center (UI):** Custom dark-theme **Streamlit** dashboard featuring:
  - Live telemetry KPIs (Vehicles Processed, Revenue Collected, Average OCR Confidence, Active Gate Mode)
  - Digital Indian HSRP number plate preview card with editable operator override
  - Vehicle-category tariff matrix (`Car / LMV`, `2-Wheeler`, `Commercial / Heavy`, `Electric Vehicle (EV)`)
  - Automated CSV gate ledger logging and one-click CSV export

## Project Structure
```text
anpr-system/
├── .streamlit/
│   └── config.toml         # Custom dark cyber-HUD theme configuration
├── sample_images/          # Sample vehicle and traffic test images
├── screenshots/            # Dashboard output screenshots
├── app.py                  # Streamlit Vision Command Center & Toll/Parking UI
├── anpr_pipeline.py        # Detection, CLAHE enhancement, Otsu segmentation & EasyOCR
├── generate_samples.py     # Synthetic Indian HSRP vehicle plate generator
├── parking_log.csv         # Auto-generated toll & parking telemetry ledger
├── requirements.txt        # Python dependencies
├── .gitignore              # Git ignore rules
└── README.md               # Project documentation
```

## Dataset
- **Indian Vehicle Number Plate Dataset** (Kaggle)
- Compatible with **OpenALPR** and **CCPD (Chinese City Parking Dataset)**
- Includes `generate_samples.py` to generate synthetic Indian HSRP test plates (Private, Commercial, and EV)

## Tech Stack
- **Language:** Python
- **Computer Vision & Image Processing:** OpenCV, NumPy, Pillow
- **Deep Learning & OCR:** Ultralytics YOLOv8, EasyOCR, PyTorch
- **Dashboard & Data Logging:** Streamlit, Pandas

## Installation & How to Run
```bash
# 1. Clone the repository
git clone https://github.com/Suraj713427/anpr-system.git
cd anpr-system

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Generate synthetic sample vehicle images
python generate_samples.py

# 5. Launch the ANPR Vision Command Center
streamlit run app.py
```

## Output Screenshots
![ANPR Vision Command Center](screenshots/dashboard_1.png)
![HSRP Plate & Telemetry Log](screenshots/dashboard_2.png)

