# NYCFlights13 - Flight Delay Analysis

> **Phân tích độ trễ chuyến bay sử dụng dữ liệu NYCFlights13 (2013)**

## 🎯 Mục tiêu dự án

- Phân tích các yếu tố ảnh hưởng đến độ trễ chuyến bay
- Tạo dashboard tương tác với Streamlit để hiển thị insights
- Phân tích xu hướng và mẫu trễ chuyến bay
- Cung cấp insights cho quản lý hàng không

## 📊 Dữ liệu

- **Nguồn**: NYCFlights13 dataset (2013)
- **Kích thước**: 32,735 chuyến bay
- **Sân bay**: JFK, LGA, EWR (New York)
- **Features**: carrier, origin, dest, hour, month, day, distance

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Clone repository
git clone https://github.com/huongnth-cpu/Predict-the-flight-delay-hour.git
cd Predict-the-flight-delay-hour

# Run setup script
python scripts/setup_environment.py

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Verify Data
```bash
python scripts/check_data.py
```

### 3. Run Analysis Pipeline
```bash
# Data processing and analysis
python src/data/data_processing.py

# Statistical analysis
python src/analysis/delay_analysis.py

# Generate reports
python src/reports/generate_reports.py

# Dashboard
streamlit run dashboard/app.py
```

## 📁 Project Structure

```
nycflights13-prediction/
├── data/           # Data files
├── src/            # Source code
├── dashboard/      # Streamlit app
├── models/         # Trained models
├── outputs/        # Results and reports
├── tests/          # Unit tests
└── docs/           # Documentation
```

## 🛠️ Development

### Code Quality
```bash
# Format code
black src/ tests/

# Lint code
flake8 src/ tests/

# Type checking
mypy src/

# Run tests
pytest tests/
```

## 📈 Expected Results

- **F1 Score**: > 0.60
- **Response Time**: < 1 second
- **User Satisfaction**: > 4/5

## 📝 Documentation

- [Installation Guide](docs/INSTALLATION.md)
- [User Guide](docs/USER_GUIDE.md)
- [API Documentation](docs/API_DOCUMENTATION.md)

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Commit changes
4. Push to branch
5. Create Pull Request

## 📄 License

MIT License - see LICENSE file for details