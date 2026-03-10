@echo off
REM run_mobile_tunnel.bat
REM Local Mobile Tunnel helper for Streamlit on Windows

echo Starting Streamlit locally in the background...
start /b streamlit run dashboard.py --server.port=8501 --server.address=127.0.0.1 > streamlit.log 2>&1

echo Starting Pinggy tunnel on port 8501...
echo When the tunnel starts, scan the QR code or use the provided URL on your mobile device.
ssh -p 443 -R0:localhost:8501 a.pinggy.io

echo Stopping local Streamlit...
taskkill /F /IM streamlit.exe /T
