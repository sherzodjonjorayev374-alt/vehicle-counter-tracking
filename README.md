<h1 align="center">🚦 Vehicle Counter & Tracker</h1>
<p align="center">
  <img src="https://img.shields.io/badge/YOLOv8-111F68?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/ByteTrack-tracking-blue?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

<p align="center">Counts cars, motorcycles, buses and trucks crossing a virtual line — for traffic analytics and smart-city use cases.</p>

## ⚙️ How it works
1. **Detect** vehicles with YOLOv8
2. **Track** each one with a persistent ID (ByteTrack)
3. **Count** when a track's center crosses the line (direction-aware: IN / OUT)

## 🚀 Usage
```bash
pip install -r requirements.txt
python counter.py --source traffic.mp4 --line 0.6 --show
```
Results: `output/counted.mp4` and `output/counts.csv` (per-class IN/OUT).

## 📄 License
MIT © Sherzodjon Jorayev
