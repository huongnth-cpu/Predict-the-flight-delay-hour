@echo off
echo ========================================
echo   Push to GitHub
echo ========================================
echo.

REM Set Git configuration
git config user.email "huongnth@vaa.edu.vn"
git config user.name "huongnth-cpu"

REM Add all files
echo Adding files...
git add .

REM Commit changes
echo Committing...
git commit -m "Update: NYCFlights13 Flight Delay Prediction Project"

REM Push to GitHub
echo Pushing to GitHub...
git push origin main

echo.
echo ========================================
echo   Successfully pushed to GitHub!
echo ========================================
echo Repository: https://github.com/huongnth-cpu/Predict-the-flight-delay-hour.git
echo.
pause
