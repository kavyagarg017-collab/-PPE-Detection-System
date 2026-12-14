@echo off
call venv\Scripts\activate
pip install -q "streamlit>=1.50" pandas
echo.
echo Opening the PPE website in your browser. Keep this window open. Close it to stop the website.
streamlit run app.py
pause
